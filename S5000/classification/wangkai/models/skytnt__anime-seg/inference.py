#!/usr/bin/env python3
"""Single-GPU S5000 evaluation runner for skytnt/anime-seg on ToonOut."""
import argparse, hashlib, io, json, os, sys, tarfile, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("/home/ecs-user/model inference for GPU adaptation/dataset/ToonOut")
WEIGHTS = MODEL_DIR / "weights" / "isnetis.ckpt"
VENDOR = MODEL_DIR / "inference" / "vendor"
NATIVE = MODEL_DIR / "inference" / "native"
sys.path.insert(0, str(NATIVE))
sys.path.insert(0, str(VENDOR))
from model import ISNetDIS
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def sync(device):
    torch.musa.synchronize(device)

def read_member(archives, asset):
    name = asset["path"]
    if name not in archives:
        archives[name] = tarfile.open(DATA_DIR / name, "r:*")
    payload = archives[name].extractfile(asset["archive_member"]).read()
    return Image.open(io.BytesIO(payload)).convert("RGB" if asset["role"] == "image" else "L")

def prep_image(image, size):
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h0, w0 = arr.shape[:2]
    h, w = (size, int(size * w0 / h0)) if h0 > w0 else (int(size * h0 / w0), size)
    h, w = max(1, h), max(1, w)
    resized = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    top, left = (size - h) // 2, (size - w) // 2
    canvas[top:top+h, left:left+w] = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(canvas.transpose(2, 0, 1)[None]).float()
    return tensor, (h0, w0, h, w, top, left)

def post_mask(pred, shape, size):
    h0, w0, h, w, top, left = shape
    p = pred[top:top+h, left:left+w]
    im = Image.fromarray(np.clip(p * 255.0, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.resize((w0, h0), Image.Resampling.BILINEAR), dtype=np.uint8)

def run_ap(rows, run_dir):
    gt = {"info": {"description": "ToonOut binary foreground class-region mask AP"},
          "images": [], "categories": [{"id": 1, "name": "foreground"}], "annotations": []}
    detections = []
    archives = {}
    try:
        for image_id, row in enumerate(rows, 1):
            assets = {x["role"]: x for x in row["assets"]}
            gt_img = read_member(archives, assets["mask"])
            gt_mask = np.asarray(gt_img, dtype=np.uint8) >= 128
            pred_path = run_dir / "masks" / f"{image_id:06d}.png"
            pred_mask = np.asarray(Image.open(pred_path).convert("L"), dtype=np.uint8) >= 128
            if gt_mask.shape != pred_mask.shape:
                raise ValueError(f"mask size mismatch for {row['sample_id']}: {gt_mask.shape} vs {pred_mask.shape}")
            h, w = gt_mask.shape
            gt["images"].append({"id": image_id, "height": h, "width": w})
            def encode(mask):
                rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("ascii")
                return rle
            if gt_mask.any():
                rle = encode(gt_mask)
                gt["annotations"].append({"id": len(gt["annotations"])+1, "image_id": image_id,
                    "category_id": 1, "segmentation": rle, "area": int(gt_mask.sum()),
                    "bbox": mask_utils.toBbox(rle).tolist(), "iscrowd": 0})
            if pred_mask.any():
                rle = encode(pred_mask)
                detections.append({"image_id": image_id, "category_id": 1,
                    "segmentation": rle, "score": 1.0})
    finally:
        for tar in archives.values(): tar.close()
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    if not detections:
        raise RuntimeError("model generated no foreground masks")
    dt = coco.loadRes(detections)
    evaluator = COCOeval(coco, dt, "segm")
    evaluator.params.imgIds = [x["id"] for x in gt["images"]]
    evaluator.params.catIds = [1]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {"metric": "Mask AP@[.50:.95]", "metric_kind": "derived_class_region_mask_ap",
        "dataset": "ToonOut validation", "sample_count": len(rows),
        "mask_ap": float(evaluator.stats[0]), "ap50": float(evaluator.stats[1]),
        "ap75": float(evaluator.stats[2]), "ground_truth_regions": len(gt["annotations"]),
        "prediction_regions": len(detections), "score_policy": "constant 1.0 per image",
        "region_definition": "one thresholded binary foreground union mask per image",
        "ground_truth_threshold": "grayscale >= 128", "prediction_threshold": "matte >= 128",
        "ignored_pixels": "none"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault("MUSA_VISIBLE_DEVICES", "5")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if not torch.musa.is_available():
        raise RuntimeError("torch_musa reports no available device")
    rows = [json.loads(line) for line in (DATA_DIR / "evaluation_samples.jsonl").read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: row["sample_id"])
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise RuntimeError("No ToonOut evaluation rows found")
    run_id = "toonout_validation_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = MODEL_DIR / "result" / run_id
    (run_dir / "masks").mkdir(parents=True)
    (run_dir / "timing").mkdir()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError("Expected state_dict checkpoint")
    if any(k.startswith("net.") for k in state):
        state = {k[4:]: v for k, v in state.items() if k.startswith("net.")}
    model = ISNetDIS()
    incompat = model.load_state_dict(state, strict=True)
    model.eval().to(device)
    print(f"Loaded native ISNetDIS on {device}; weights={WEIGHTS.stat().st_size} bytes; incompatible={incompat}", flush=True)

    archives, forward_ms, manifest_rows = {}, [], []
    warm_assets = {x["role"]: x for x in rows[0]["assets"]}
    warm_image = read_member(archives, warm_assets["image"])
    warm_tensor, _ = prep_image(warm_image, args.img_size)
    with torch.inference_mode():
        _ = model(warm_tensor.to(device))
        sync(device)
    warmup_seconds = 0.0
    print("Completed 1 warmup image; timed inference starts now.", flush=True)
    total_start = time.perf_counter()
    try:
        for idx, row in enumerate(rows, 1):
            assets = {x["role"]: x for x in row["assets"]}
            image = read_member(archives, assets["image"])
            tensor, shape = prep_image(image, args.img_size)
            tensor = tensor.to(device)
            with torch.inference_mode():
                sync(device)
                t0 = time.perf_counter()
                outputs, _ = model(tensor)
                pred = torch.sigmoid(outputs[0])[0, 0]
                sync(device)
                elapsed = (time.perf_counter() - t0) * 1000.0
            forward_ms.append(elapsed)
            p = pred.float().cpu().numpy()
            matte = post_mask(p, shape, args.img_size)
            Image.fromarray(matte, mode="L").save(run_dir / "masks" / f"{idx:06d}.png")
            manifest_rows.append({"image_id": idx, "sample_id": row["sample_id"],
                "image_archive": assets["image"]["path"], "image_member": assets["image"]["archive_member"],
                "mask_archive": assets["mask"]["path"], "mask_member": assets["mask"]["archive_member"],
                "forward_ms": elapsed, "width": int(matte.shape[1]), "height": int(matte.shape[0])})
            if idx % 10 == 0 or idx == len(rows):
                print(f"processed {idx}/{len(rows)}; forward_mean={np.mean(forward_ms):.2f} ms/image", flush=True)
    finally:
        for tar in archives.values(): tar.close()
    elapsed_total = time.perf_counter() - total_start
    (run_dir / "predictions.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in manifest_rows))
    ap = run_ap(rows, run_dir)
    ap.update({"model": "skytnt/anime-seg", "hardware": "MTT S5000", "device": str(device),
        "input_size": args.img_size, "precision": "float32", "run_id": run_id,
        "inference_total_seconds_excluding_metric": elapsed_total,
        "forward_mean_ms_per_image": float(np.mean(forward_ms)),
        "forward_p50_ms_per_image": float(np.median(forward_ms)),
        "forward_p95_ms_per_image": float(np.percentile(forward_ms, 95)),
        "forward_total_seconds": float(np.sum(forward_ms) / 1000.0), "warmup_samples": 1})
    (run_dir / "mask_ap.json").write_text(json.dumps(ap, indent=2, ensure_ascii=False)+"\n")
    (run_dir / "timing.json").write_text(json.dumps({"sample_count": len(rows),
        "input_size": args.img_size, "precision": "float32", "device": str(device),
        "forward_mean_ms_per_image": ap["forward_mean_ms_per_image"],
        "forward_p50_ms_per_image": ap["forward_p50_ms_per_image"],
        "forward_p95_ms_per_image": ap["forward_p95_ms_per_image"],
        "forward_total_seconds": ap["forward_total_seconds"],
        "inference_total_seconds_excluding_metric": elapsed_total, "warmup_samples": 1}, indent=2)+"\n")
    (run_dir / "run_config.json").write_text(json.dumps({"model": "skytnt/anime-seg",
        "dataset": "ToonOut validation", "sample_count": len(rows), "img_size": args.img_size,
        "device": str(device), "precision": "float32", "seed": 1, "warmup_samples": 1,
        "protocol": "native ISNet preprocessing; aspect fit and zero pad; thresholded foreground Mask AP",
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()}, indent=2)+"\n")
    print(json.dumps({"run_dir": str(run_dir), **ap}, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
