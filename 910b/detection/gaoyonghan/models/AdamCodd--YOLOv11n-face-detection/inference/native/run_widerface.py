"""YOLO face detection with WIDER FACE easy/medium/hard evaluation."""
import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from run_model import core, digest, file_hash

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1]
EVAL = HERE / "assets/widerface_evaluator"
WEIGHT = MODEL / "weights/AdamCodd/YOLOv11n-face-detection/model.pt"
SETTINGS = dict(imgsz=640, conf=.001, iou=.7, max_det=3000, half=False, verbose=False)


def wider_metrics(out, records, gt_dir, fingerprint):
    predictions = out / "wider_predictions"
    for record in records:
        folder = predictions / record["event"]
        folder.mkdir(parents=True, exist_ok=True)
        name = record["filename"]
        boxes = record["boxes"]
        rows = "".join(" ".join(f"{value:.8f}" for value in box) + "\n" for box in boxes)
        (folder / (name + ".txt")).write_text(f"{name}.jpg\n{len(boxes)}\n{rows}")
    sys.path.insert(0, str(EVAL))
    from evaluation import evaluation

    aps = evaluation(str(predictions), str(gt_dir))
    if len(aps) != 3 or not np.isfinite(aps).all():
        raise RuntimeError(f"Invalid WIDER FACE AP: {aps}")
    return dict(
        easy_AP=float(aps[0]), medium_AP=float(aps[1]), hard_AP=float(aps[2]),
        unit="fraction_0_to_1", evaluation_images=len(records),
        protocol_fingerprint=fingerprint,
        reference_check="same benchmark; author inference settings incompletely specified",
    )


def run(dataset, out, limit):
    from npu_predictor import create_model, device, torch

    device_info = device()
    gt_dir = dataset / "eval_tools/ground_truth"
    gt = loadmat(gt_dir / "wider_face_val.mat")
    samples = [(str(e[0][0]), str(f[0][0])) for e, fs in zip(gt["event_list"], gt["file_list"])
               for f in fs[0]]
    if len(samples) != 3226 or len(set(samples)) != len(samples):
        raise ValueError("Expected 3226 distinct WIDER FACE validation images.")
    selected = samples[:limit] if limit else samples
    protocol = {
        "sequence": 26, "model_id": "AdamCodd/YOLOv11n-face-detection",
        "dataset": "WIDER FACE validation 3226",
        "weight_sha256": file_hash(WEIGHT), "script_sha256": file_hash(Path(__file__)),
        "predictor_sha256": file_hash(HERE / "npu_predictor.py"),
        "gt_sha256": {p.name: file_hash(p) for p in gt_dir.glob("*.mat")},
        "evaluator_sha256": {p.name: file_hash(p) for p in EVAL.glob("*")
                             if p.suffix in {".py", ".pyx", ".so", ".json"}},
        "evaluator_revision": json.loads((EVAL / "revision.json").read_text()),
        "evaluator_patches": ["numpy.float -> numpy.float64", "remove unused IPython debugger import",
                              "return AP list", "precision=0 when no proposals"],
        "input_size": SETTINGS["imgsz"], "conf": SETTINGS["conf"], "nms_iou": SETTINGS["iou"],
        "max_det": SETTINGS["max_det"], "half": SETTINGS["half"], "iou_match": .5,
        "device": str(device_info), "device_name": torch.npu.get_device_name(0),
        "hf32_conv": torch.npu.conv.allow_hf32, "hf32_matmul": torch.npu.matmul.allow_hf32,
        "fidelity": "reference_baseline; author inference settings not fully specified",
        "runtime_versions": core.runtime_versions(),
    }
    fingerprint = digest(protocol)
    path = out / "status.json"
    status = {"sequence": 26, "task": "widerface", "model_id": protocol["model_id"],
              "phase": "smoke" if limit else "full", "protocol": protocol,
              "protocol_fingerprint": fingerprint, "state": "running", "started_at": time.time()}
    core.atomic_json(path, status)
    try:
        model, predictor = create_model(WEIGHT)
        predictions = []
        start = time.perf_counter()
        with zipfile.ZipFile(dataset / "data/WIDER_val.zip") as archive:
            for index, (event, name) in enumerate(selected, 1):
                data = archive.read(f"WIDER_val/images/{event}/{name}.jpg")
                with Image.open(io.BytesIO(data)) as source:
                    image = source.convert("RGB")
                result = model.predict(image, device=device_info, predictor=predictor, **SETTINGS)[0]
                xyxy = result.boxes.xyxy.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                boxes = [[x1, y1, x2-x1, y2-y1, score] for (x1, y1, x2, y2), score in zip(xyxy, scores)]
                boxes.sort(key=lambda box: -box[4])
                record = {"event": event, "filename": name, "boxes": boxes}
                core.append_jsonl(out / "predictions.jsonl", record)
                predictions.append(record)
                if index in (1, len(selected)) or index % 100 == 0:
                    print(f"WIDER {index} / {len(selected)}", flush=True)
        durations = model.predictor.forward_seconds
        if len(durations) != len(selected):
            raise RuntimeError("Forward timing count differs from prediction count.")
        elapsed = time.perf_counter() - start
        total = sum(durations)
        timing = {
            "images": len(selected), "batch_size": 1,
            "model_call_seconds": total, "model_images_per_second": len(selected) / total,
            "per_image_forward_seconds": durations, "image_loop_seconds": elapsed,
            "image_loop_images_per_second": len(selected) / elapsed,
            "forward_scope": "synchronized AutoBackend forward, excluding predictor warmup",
            "loop_scope": "ZIP read, decode, predict (including first warmup), host transfer and JSONL write",
        }
        core.atomic_json(out / "timing.json", timing)
        if not limit:
            metrics = wider_metrics(out, predictions, gt_dir, fingerprint)
            core.atomic_json(out / "metrics.json", metrics)
            status["metrics"] = metrics
        status.update(state="partial_complete" if limit else "complete", smoke_passed=bool(limit),
                      completed_images=len(predictions), total_images=len(samples))
    except BaseException as exc:
        status.update(state="failed", error=repr(exc))
        raise
    finally:
        status["elapsed_seconds"] = time.time() - status["started_at"]
        core.atomic_json(path, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-images", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.max_images < 3226:
        parser.error("Expected 0 for full evaluation or 1–3225 for smoke.")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.dataset, args.output, args.max_images)


if __name__ == "__main__":
    main()
