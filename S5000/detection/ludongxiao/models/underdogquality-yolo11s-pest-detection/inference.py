"""Run the published IP102 pest detector on the COCO-format test split."""

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import perf_counter

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
MODEL = "underdogquality/yolo11s-pest-detection"
DATASET = "IP102-detection-coco"
MODEL_REVISION = "b64a9302e50ae089e52b770fe0d054ac77c1c3d8"
DATASET_REVISION = "zenodo:15546419"
WEIGHTS = MODEL_DIR / "weights/best.pt"
INPUT_SIZE = 640

sys.path.insert(0, str(PROJECT_DIR / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


def start_s5000_environment():
    conda = Path.home() / "workspace/shared/miniconda3"
    python = Path(os.environ.get("DETECTION_PYTHON", conda / "envs/ludongxiao_musa/bin/python3.10"))
    runtime = MODEL_DIR.parents[1] / "environment/.runtime"
    paths = [runtime / "ultralytics-8.3.112-cpuvision", runtime / "ultralytics-8.3.228-cpuvision"]
    libraries = [python.parent.parent / "lib", conda / "lib", Path("/usr/local/musa/lib")]
    env = os.environ.copy()
    for name, values in [("PYTHONPATH", paths), ("LD_LIBRARY_PATH", libraries)]:
        env[name] = os.pathsep.join([*map(str, values), *filter(None, [env.get(name)])])
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.update(PEST_S5000_READY="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
               PYTHONDONTWRITEBYTECODE="1")
    os.execve(python, [str(python), "-u", str(MODEL_DIR / "inference.py"), *sys.argv[1:]], env)


def load_detector(device):
    import numpy as np
    import torch
    from torch import nn
    from ultralytics.nn.modules.block import Attention, Bottleneck, C2PSA, C3k, C3k2, DFL, PSABlock, SPPF
    from ultralytics.nn.modules.conv import Concat, Conv, DWConv
    from ultralytics.nn.modules.head import Detect
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.utils.loss import BboxLoss, DFLoss, v8DetectionLoss
    from ultralytics.utils.tal import TaskAlignedAssigner

    checkpoint_types = [
        Attention, Bottleneck, C2PSA, C3k, C3k2, DFL, PSABlock, SPPF, Concat, Conv, DWConv,
        Detect, DetectionModel, nn.BatchNorm2d, nn.Conv2d, nn.Identity, nn.MaxPool2d,
        nn.ModuleList, nn.Sequential, nn.SiLU, nn.Upsample, nn.BCEWithLogitsLoss, set,
        IterableSimpleNamespace, BboxLoss, DFLoss, v8DetectionLoss, TaskAlignedAssigner,
        np.dtype, np.dtypes.Float64DType, (np.core.multiarray.scalar, "numpy._core.multiarray.scalar"),
    ]
    with torch.serialization.safe_globals(checkpoint_types):
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
    return model.fuse(verbose=False).to(device), checkpoint["version"], checkpoint["train_args"]


def publish(output, run, ground_truth, annotation_path):
    bundle = output / "standardized_detection"
    bundle.mkdir()
    if run["scope"] == "full":
        shutil.copyfile(annotation_path, bundle / "annotations.json")
    else:
        image_ids = set(run["completed_image_ids"])
        subset = dict(ground_truth)
        subset["images"] = [image for image in ground_truth["images"] if image["id"] in image_ids]
        subset["annotations"] = [
            row for row in ground_truth["annotations"] if row["image_id"] in image_ids
        ]
        write(bundle / "annotations.json", subset)
    shutil.copyfile(output / "predictions.json", bundle / "predictions.json")
    write(bundle / "protocol.json", {
        "schema": COCO_SCHEMA, "scoring_ready": True, "evaluation": POLICY, "model": MODEL,
        "dataset": {
            "id": DATASET, "revision": DATASET_REVISION, "split": "test", "scope": run["scope"],
            "ground_truth_source_sha256": run["annotations_sha256"],
        },
        "completed_image_ids": run["completed_image_ids"],
        "prediction_count": run["prediction_count"],
        "artifact_sha256": {
            "annotations.json": file_hash(bundle / "annotations.json"),
            "predictions.json": run["predictions_sha256"],
        },
    })
    write(output / "inference_output.json", {
        "state": "completed", "task": "detection", "scoring_ready": True, "bundles": [bundle.name],
    })


def run_inference(args):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or MODEL_DIR / "result" / f"ip102_detection_coco_test_{stamp}").resolve()
    output.mkdir(parents=True)
    os.environ["YOLO_CONFIG_DIR"] = str(output / ".ultralytics")

    import cv2
    import numpy as np
    import torch
    import torch_musa
    from ultralytics import __version__
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import non_max_suppression, scale_boxes

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    detector, training_version, train_args = load_detector(device)
    side = INPUT_SIZE
    confidence = 0.001
    iou = train_args["iou"]
    max_det = train_args["max_det"]
    letterbox = LetterBox(new_shape=(side, side), auto=False)

    dataset = args.dataset.resolve()
    annotation_path = dataset / "annotations/instances_test.json"
    truth = read(annotation_path)
    images = sorted(truth["images"], key=lambda row: row["id"])
    selected = images[:args.limit]
    category_by_name = {row["name"]: row["id"] for row in truth["categories"]}
    category_by_label = {label: category_by_name[name] for label, name in detector.names.items()}
    predictions, forward_seconds = [], []

    with torch.inference_mode(), (output / "forward_timings.csv").open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, row in enumerate(selected, 1):
            path = dataset / "test" / row["file_name"]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            padded = letterbox(image=image)
            rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
            tensor = torch.from_numpy(rgb).unsqueeze(0).float().div_(255).to(device)
            if index == 1:
                for _ in range(args.warmup):
                    detector(tensor)
            synchronize(device)
            start = perf_counter()
            raw, _ = detector(tensor)
            synchronize(device)
            elapsed = perf_counter() - start
            timings.writerow([row["id"], row["file_name"], elapsed])
            forward_seconds.append(elapsed)

            detections, = non_max_suppression(
                raw.cpu(), conf_thres=confidence, iou_thres=iou, max_det=max_det, multi_label=True,
            )
            height, width = image.shape[:2]
            gain = side / max(height, width)
            pad = ((side - round(width * gain)) // 2, (side - round(height * gain)) // 2)
            scale_boxes((side, side), detections[:, :4], (height, width), ratio_pad=((gain, gain), pad))
            for x1, y1, x2, y2, score, label in detections.tolist():
                if x2 > x1 and y2 > y1:
                    predictions.append(dict(
                        image_id=row["id"], category_id=category_by_label[int(label)],
                        bbox=[x1, y1, x2 - x1, y2 - y1], score=score,
                    ))
            if index == 1 or index % 100 == 0 or index == len(selected):
                print(f"{MODEL}: {index}/{len(selected)} images", flush=True)

    prediction_path = output / "predictions.json"
    write(prediction_path, predictions)
    write(output / "model_info.json", {
        "repository": MODEL, "weight_revision": MODEL_REVISION, "weight_file": WEIGHTS.name,
        "weight_sha256": file_hash(WEIGHTS), "training_ultralytics_version": training_version,
        "inference_ultralytics_version": __version__, "input_size": [side, side],
        "checkpoint_training_imgsz": train_args["imgsz"],
        "model_names": detector.names, "category_ids_by_label": category_by_label,
        "nms": dict(device="cpu", confidence=confidence, iou=iou, max_det=max_det),
    })
    run = {
        "schema": "coco-bbox-inference/v1", "model": MODEL, "dataset": DATASET,
        "dataset_revision": DATASET_REVISION, "split": "test",
        "scope": "full" if len(selected) == len(images) else "subset", "device": str(device),
        "gpu_name": torch.musa.get_device_name(device) if device.type == "musa" else None,
        "musa_visible_devices": os.environ.get("MUSA_VISIBLE_DEVICES"),
        "command": [sys.executable, *sys.argv], "dataset_directory": str(dataset),
        "annotations_sha256": file_hash(annotation_path), "predictions_sha256": file_hash(prediction_path),
        "completed_image_ids": [row["id"] for row in selected], "prediction_count": len(predictions),
        "timing": {
            "warmup_iterations": args.warmup, "actual_timed_images": len(forward_seconds),
            "total_forward_seconds": sum(forward_seconds),
            "average_forward_ms_per_image": 1000 * mean(forward_seconds),
            "scope": "Synchronized model forward including YOLO head decoding",
        },
        "math_settings": dict(dtype="float32", batch_size=1, tf32=False),
    }
    write(output / "run.json", run)
    publish(output, run, truth, annotation_path)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "dataset/ip102-detection-coco")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if not os.environ.get("PEST_S5000_READY"):
        start_s5000_environment()
    run_inference(args)


if __name__ == "__main__":
    main()
