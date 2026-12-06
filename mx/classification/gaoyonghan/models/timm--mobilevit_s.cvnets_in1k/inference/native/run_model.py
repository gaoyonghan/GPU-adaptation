#!/usr/bin/env python3
"""Native validation inference for a timm checkpoint (MACA/CUDA agnostic).

Supports two dataset layouts, chosen by index.json:
  * folder layout : index.json has "classes", images under val/<wnid>/*.JPEG   (ImageNet-1k)
  * manifest layout: index.json has "samples": [{sample_id, path, label}]     (21k holdout)
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config


def collect(data_root, index):
    if "samples" in index:
        return [(s["path"], int(s["label"])) for s in index["samples"]]
    classes = index["classes"]
    items = []
    for cls_dir in sorted((data_root / "val").iterdir()):
        if not cls_dir.is_dir():
            continue
        label = classes.index(cls_dir.name)
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in (".jpeg", ".jpg", ".png"):
                items.append((str(f.relative_to(data_root)), label))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    model_root = args.config.resolve().parents[1]
    data_root = model_root.parents[3] / cfg["dataset_root"]
    index = json.loads((data_root / "index.json").read_text())
    images = collect(data_root, index)
    if args.limit:
        images = images[: args.limit]

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    status = dict(state="running", model=cfg["model_id"], expected_images=len(images),
                  completed_images=0, dataset=cfg["dataset_root"], device=args.device)
    status_path.write_text(json.dumps(status, indent=2))

    weights = model_root / cfg["weights"] / "model.safetensors"
    if weights.is_file():
        model = timm.create_model(cfg["timm_name"], pretrained=True, num_classes=cfg["num_classes"],
                                  pretrained_cfg_overlay=dict(file=str(weights)))
    else:
        raise FileNotFoundError(weights)
    model = model.eval().to(args.device)
    dcfg = resolve_data_config({}, model=model)
    transform = create_transform(**dcfg, is_training=False)

    started = time.time()
    done = correct1 = correct5 = 0
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for start in range(0, len(images), args.batch_size):
            batch = images[start:start + args.batch_size]
            tensors = torch.stack([transform(Image.open(data_root / rel).convert("RGB")) for rel, _ in batch]).to(args.device)
            with torch.no_grad():
                probs = model(tensors).softmax(dim=1)
                top_p, top_i = probs.topk(5, dim=1)
            top_p, top_i = top_p.cpu().numpy(), top_i.cpu().numpy()
            for k, (rel, label) in enumerate(batch):
                ranking = [int(v) for v in top_i[k]]
                stream.write(json.dumps(dict(sample_id=rel, target=int(label), prediction=ranking[0],
                                             topk=ranking, topk_scores=[round(float(v), 6) for v in top_p[k]])) + "\n")
                correct1 += int(ranking[0] == label)
                correct5 += int(label in ranking)
                done += 1
            status.update(completed_images=done, elapsed_seconds=round(time.time() - started, 1))
            status_path.write_text(json.dumps(status, indent=2))

    status.update(state="completed", completed_images=done,
                  elapsed_seconds=round(time.time() - started, 1),
                  images_per_second=round(done / max(time.time() - started, 1e-9), 2),
                  accuracy=correct1 / done, top5_accuracy=correct5 / done,
                  input_size=list(dcfg["input_size"]), crop_pct=dcfg["crop_pct"],
                  params_million=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                  predictions_sha256=hashlib.sha256((out / "predictions.jsonl").read_bytes()).hexdigest())
    status_path.write_text(json.dumps(status, indent=2))
    print(json.dumps({k: status[k] for k in ("state", "completed_images", "accuracy", "top5_accuracy")}))


if __name__ == "__main__":
    main()
