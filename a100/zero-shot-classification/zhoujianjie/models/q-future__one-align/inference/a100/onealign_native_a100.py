#!/usr/bin/env python3
"""Strict OneAlign unseen-IQA preflight and official-protocol evaluator."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[4])
SPEC_PATH = ROOT / "evaluation_audit/onealign_unseen_official_spec.json"
RESULT_ROOT = ROOT / "evaluation_audit/results/onealign_unseen_official"


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def preflight() -> tuple[dict, dict, list[str]]:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    model = spec["model"]
    dataset = spec["dataset"]
    evaluator = spec["evaluator"]
    model_root = ROOT / model["local_dir"]
    data_root = ROOT / dataset["local_root"]
    receipt_path = model_root / "download_receipt.json"
    manifest_path = ROOT / dataset["manifest"]
    errors: list[str] = []

    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if receipt.get("model_id") != model["model_id"] or receipt.get("revision") != model["revision"]:
        errors.append("checkpoint ID/revision mismatch")
    if manifest.get("status") != "verified_eval_only":
        errors.append("official evaluation-only dataset manifest missing or invalid")
    if manifest.get("dataset_revision") != dataset["revision"]:
        errors.append("official dataset revision mismatch")
    if manifest.get("total_images") != 5883:
        errors.append("official test image total must be 5,883")
    if manifest.get("train_payload_downloaded") is not False:
        errors.append("manifest does not prove train_payload_downloaded=false")
    evaluator_root = ROOT / evaluator["local_dir"]
    if not evaluator_root.is_dir() or git_head(evaluator_root) != evaluator["commit"]:
        errors.append("official evaluator commit mismatch")

    for slug, reference in spec["official_reference"].items():
        test_json = data_root / "test_jsons" / f"{slug}.json"
        if not test_json.is_file():
            errors.append(f"missing official test JSON: {slug}")
            continue
        rows = json.loads(test_json.read_text(encoding="utf-8"))
        if len(rows) != reference["images"]:
            errors.append(f"{slug}: official test JSON count mismatch")
            continue
        missing = []
        for row in rows:
            relative = row.get("image") or row.get("img_path")
            if not relative or not (data_root / relative).is_file():
                missing.append(relative)
                if len(missing) == 5:
                    break
        if missing:
            errors.append(f"{slug}: missing referenced test images: {missing}")

    mapping = {
        "checkpoint": f"{model['model_id']}@{model['revision']}",
        "dataset": f"{dataset['repo_id']}@{dataset['revision']}",
        "split": dataset["split"],
        "protocol": spec["protocol"],
        "official_reference": spec["official_reference"],
        "excluded_seen_or_training_datasets": spec["excluded"],
        "status": "PASS" if not errors else "HARD_FAIL",
        "errors": errors,
    }
    print(json.dumps(mapping, indent=2, ensure_ascii=False))
    return spec, manifest, errors


def run(spec: dict, device: str) -> None:
    evaluator_root = ROOT / spec["evaluator"]["local_dir"]
    sys.path.insert(0, str(evaluator_root))

    import numpy as np
    import torch
    from PIL import Image, ImageFile
    from scipy.stats import kendalltau, pearsonr, spearmanr

    from q_align.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from q_align.conversation import conv_templates
    from q_align.mm_utils import get_model_name_from_path, tokenizer_image_token
    from q_align.model.builder import load_pretrained_model

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    model_path = str((ROOT / spec["model"]["local_dir"]).resolve())
    data_root = ROOT / spec["dataset"]["local_root"]
    tokenizer, model, processor, _ = load_pretrained_model(
        model_path,
        None,
        get_model_name_from_path(model_path),
        False,
        False,
        device=device,
    )
    protocol = spec["protocol"]
    conversation = conv_templates[protocol["conversation_template"]].copy()
    conversation.append_message(
        conversation.roles[0], protocol["question"] + "\n" + DEFAULT_IMAGE_TOKEN
    )
    conversation.append_message(conversation.roles[1], None)
    prompt = conversation.get_prompt() + " " + protocol["answer_prefix"]
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)
    score_tokens = protocol["score_tokens_in_order"]
    score_ids = [token_ids[1] for token_ids in tokenizer(score_tokens)["input_ids"]]
    weights = torch.tensor(protocol["score_weights"], device=device, dtype=torch.float32)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {}

    def square(image: Image.Image) -> Image.Image:
        width, height = image.size
        if width == height:
            return image
        side = max(width, height)
        result = Image.new(
            image.mode, side if isinstance(side, tuple) else (side, side),
            tuple(int(value * 255) for value in processor.image_mean),
        )
        result.paste(image, ((side - width) // 2, (side - height) // 2))
        return result

    for slug, reference in spec["official_reference"].items():
        rows = json.loads((data_root / "test_jsons" / f"{slug}.json").read_text(encoding="utf-8"))
        predictions: list[float] = []
        targets: list[float] = []
        output_path = RESULT_ROOT / f"{slug}.jsonl"
        with output_path.open("w", encoding="utf-8") as output:
            for start in range(0, len(rows), protocol["official_batch_size"]):
                batch = rows[start : start + protocol["official_batch_size"]]
                images = []
                for row in batch:
                    relative = row.get("image") or row.get("img_path")
                    images.append(square(Image.open(data_root / relative).convert("RGB")))
                pixels = processor.preprocess(images, return_tensors="pt")["pixel_values"].half().to(device)
                with torch.inference_mode():
                    torch.cuda.synchronize();tick=__import__("time").perf_counter()
                    logits = model(input_ids.repeat(len(batch), 1), images=pixels)["logits"][:, -1, score_ids]
                    scores = (torch.softmax(logits.float(), dim=-1) @ weights).cpu().tolist()
                    torch.cuda.synchronize()
                    with (RESULT_ROOT/"timing.jsonl").open("a") as t:t.write(json.dumps({"dataset":slug,"samples":len(batch),"forward_seconds":__import__("time").perf_counter()-tick})+"\n")
                for row, score in zip(batch, scores):
                    target = float(row["gt_score"])
                    predictions.append(float(score))
                    targets.append(target)
                    output.write(json.dumps({**row, "score": score}, ensure_ascii=False) + "\n")
                print(f"{slug}: {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)
        raw_signed = {
            "SRCC": float(spearmanr(predictions, targets).statistic),
            "PLCC": float(pearsonr(predictions, targets).statistic),
            "KRCC": float(kendalltau(predictions, targets, variant="b").statistic),
        }
        # LIVE and CSIQ ship DMOS targets (larger means worse), whereas the
        # model score grows with quality.  Official IQA tables report the
        # correlation magnitude so MOS- and DMOS-labelled sets are comparable.
        actual = {key: abs(value) for key, value in raw_signed.items()}
        official = {key: reference[key] for key in ("SRCC", "PLCC", "KRCC")}
        relative_gap = {
            key: abs(actual[key] - official[key]) / official[key] * 100.0
            for key in actual
        }
        summary[slug] = {
            "images": len(rows),
            "raw_signed_correlation": raw_signed,
            "actual": actual,
            "official_reference": official,
            "delta": {key: actual[key] - official[key] for key in actual},
            "relative_gap_percent": relative_gap,
            "within_5_percent_relative_all_metrics": all(
                value <= 5.0 for value in relative_gap.values()
            ),
        }
        print(json.dumps({slug: summary[slug]}, indent=2, ensure_ascii=False))
    (RESULT_ROOT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    spec, _, errors = preflight()
    if errors:
        raise SystemExit(2)
    if not args.run:
        print("Preflight passed. No GPU evaluation started; pass --run to execute.")
        return
    run(spec, args.device)


if __name__ == "__main__":
    main()
