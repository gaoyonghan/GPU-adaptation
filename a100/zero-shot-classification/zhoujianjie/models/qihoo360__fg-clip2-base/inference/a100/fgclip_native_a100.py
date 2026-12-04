#!/usr/bin/env python3
"""Strict preflight and launcher for official FG-CLIP 2 BoxClass-CN evaluation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[4])
SPEC_PATH = ROOT / "evaluation_audit/fgclip2_boxclass_cn_official_spec.json"
RESULT_ROOT = ROOT / "evaluation_audit/results/fgclip2_boxclass_cn_official"


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def preflight() -> tuple[dict, list[str]]:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    model = spec["model"]
    dataset = spec["dataset"]
    evaluator = spec["evaluator"]
    model_root = ROOT / model["local_dir"]
    data_root = ROOT / dataset["local_root"]
    receipt_path = model_root / "download_receipt.json"
    manifest_path = ROOT / dataset["manifest"]
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    errors: list[str] = []

    if receipt.get("model_id") != model["model_id"] or receipt.get("revision") != model["revision"]:
        errors.append("checkpoint ID/revision mismatch")
    if manifest.get("status") != "verified_validation_only":
        errors.append("official validation-only manifest missing or invalid")
    if manifest.get("dataset_revision") != dataset["revision"]:
        errors.append("official dataset revision mismatch")
    if manifest.get("counts") != {
        "categories": dataset["categories"],
        "images": dataset["images"],
        "annotations": dataset["annotations"],
    }:
        errors.append("official dataset counts mismatch")
    if manifest.get("train_payload_downloaded") is not False:
        errors.append("manifest does not prove train_payload_downloaded=false")
    evaluator_root = ROOT / evaluator["local_dir"]
    if not evaluator_root.is_dir() or git_head(evaluator_root) != evaluator["commit"]:
        errors.append("official evaluator commit mismatch")
    annotation_path = data_root / "annotations/valid_category_data_total_zh.json"
    if not annotation_path.is_file():
        errors.append("official validation annotation is missing")
    if not (data_root / "images").is_dir():
        errors.append("official validation images are missing")

    mapping = {
        "checkpoint": f"{model['model_id']}@{model['revision']}",
        "dataset": f"{dataset['repo_id']}@{dataset['revision']}",
        "split": dataset["split"],
        "protocol": spec["protocol"],
        "metrics": spec["metrics"],
        "status": "PASS" if not errors else "HARD_FAIL",
        "errors": errors,
    }
    print(json.dumps(mapping, indent=2, ensure_ascii=False))
    return spec, errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--nproc", type=int, default=1)
    args = parser.parse_args()
    spec, errors = preflight()
    if errors:
        raise SystemExit(2)
    if not args.run:
        print("Preflight passed. No GPU evaluation started; pass --run to execute.")
        return

    model_root = (ROOT / spec["model"]["local_dir"]).resolve()
    data_root = (ROOT / spec["dataset"]["local_root"]).resolve()
    evaluator_root = (ROOT / spec["evaluator"]["local_dir"]).resolve()
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "/data/model inference for GPU adaptation/zero-shot-classification/zhoujianjie/environment_setup/native_fgclip_python.py",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(args.nproc),
        "-m",
        "fgclip2.eval.in1k.laion_cn_box_cls_ddp",
        "--model-path",
        str(model_root),
        "--model-base",
        str(model_root),
        "--ann_file",
        str(data_root / "annotations/valid_category_data_total_zh.json"),
        "--image-folder",
        str(data_root / "images"),
        "--walk_type",
        "box",
    ]
    print("RUN:", " ".join(command), flush=True)
    with (RESULT_ROOT / "official_stdout.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=evaluator_root,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
    print(f"Official output saved to {RESULT_ROOT / 'official_stdout.log'}")


if __name__ == "__main__":
    main()
