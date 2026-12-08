#!/usr/bin/env python3
"""Native inference for one timm model; supports two dataset layouts."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch_npu
import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config


def load_items(data_root, cfg, limit):
    if cfg["layout"] == "parquet":
        import pyarrow.parquet as pq
        images, labels = [], []
        for path in sorted((data_root / "data").glob("validation-*.parquet")):
            if limit:
                for batch in pq.ParquetFile(path).iter_batches(batch_size=min(limit, 64), columns=["image", "label"]):
                    batch = batch.slice(0, limit - len(images))
                    images.extend(batch.column(0).to_pylist())
                    labels.extend(batch.column(1).to_pylist())
                    if len(images) == limit:
                        break
                if len(images) == limit:
                    break
                continue
            table = pq.ParquetFile(path).read(columns=["image", "label"])
            images.extend(table.column("image").to_pylist())
            labels.extend(int(x) for x in table.column("label").to_pylist())
        return [("parquet", i, images[i], labels[i]) for i in range(len(images))]
    index = json.loads((data_root / "index.json").read_text())
    return [("file", s["path"], None, s["label"]) for s in index["samples"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != "npu" or device.index is None:
        ap.error("--device must name one Ascend device npu:N")
    torch.npu.set_device(device)

    cfg = json.loads(args.config.read_text())
    model_root = args.config.resolve().parents[1]
    data_root = model_root.parents[3] / cfg["dataset_root"]
    cfg["weights"] = str(model_root / cfg["weights"])
    items = load_items(data_root, cfg, args.limit)
    if not items:
        raise SystemExit(f"no samples found under {data_root} (layout={cfg['layout']})")
    if args.limit:
        items = items[: args.limit]

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    status = dict(state="running", model=cfg["model_id"], device=str(device),
                  batch_size=args.batch_size, expected_images=len(items), completed_images=0)
    (out / "status.json").write_text(json.dumps(status, indent=2))

    model = timm.create_model(cfg["timm_name"], pretrained=True, num_classes=cfg["num_classes"],
                              pretrained_cfg_overlay=dict(file=cfg["weights"])).eval().to(device)
    dcfg = resolve_data_config({}, model=model)
    transform = create_transform(**dcfg, is_training=False)
    pool = ThreadPoolExecutor(max_workers=16)

    def prep(item):
        kind, ref, raw, _ = item
        if kind == "parquet":
            import io
            with Image.open(io.BytesIO(raw["bytes"] if isinstance(raw, dict) else raw)) as img:
                return transform(img.convert("RGB"))
        with Image.open(data_root / ref) as img:
            return transform(img.convert("RGB"))

    started = time.time()
    done = correct1 = correct5 = 0
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for start in range(0, len(items), args.batch_size):
            batch = items[start:start + args.batch_size]
            x = torch.stack(list(pool.map(prep, batch))).to(device, non_blocking=True)
            with torch.no_grad():
                probs = model(x).softmax(dim=1)
                top_p, top_i = probs.topk(5, dim=1)
            top_p, top_i = top_p.cpu().numpy(), top_i.cpu().numpy()
            for k, item in enumerate(batch):
                label = int(item[3])
                sid = f"val-{start+k:06d}" if item[0] == "parquet" else item[1]
                ranking = [int(v) for v in top_i[k]]
                stream.write(json.dumps(dict(sample_id=sid, target=label, prediction=ranking[0],
                                             topk=ranking, topk_scores=[round(float(v), 6) for v in top_p[k]])) + "\n")
                correct1 += int(ranking[0] == label)
                correct5 += int(label in ranking)
            done += len(batch)
            status.update(completed_images=done, elapsed_seconds=round(time.time() - started, 1))
            (out / "status.json").write_text(json.dumps(status, indent=2))

    elapsed = time.time() - started
    status.update(state="completed", completed_images=done, elapsed_seconds=round(elapsed, 1),
                  images_per_second=round(done / elapsed, 2), accuracy=correct1 / done,
                  top5_accuracy=correct5 / done, input_size=list(dcfg["input_size"]),
                  params_million=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                  predictions_sha256=hashlib.sha256((out / "predictions.jsonl").read_bytes()).hexdigest())
    (out / "status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps({k: status[k] for k in ("state", "completed_images", "accuracy", "top5_accuracy")}))


if __name__ == "__main__":
    main()
