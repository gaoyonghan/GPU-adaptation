"""OneAlign LIVE-C quality-level accuracy for hardware comparison."""
from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
from shared.dataset_paths import raw_dataset

import argparse
from bisect import bisect_right
import importlib.util
import json
from pathlib import Path
import sys
import time


ROOT = Path("/data/zhoujianjie")
SETUP = ROOT / "environment_setup"
PROJECT = ROOT / "model_inference_for_GPU_adaptation"
CODE_DIR = Path(__file__).resolve().parent
MODEL = "q-future/one-align"
MOS_BOUNDS = (20, 40, 60, 80)
LEVELS = ("bad", "poor", "fair", "good", "excellent")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    sys.path[:0] = [
        str(CODE_DIR),
        str(SETUP),
        str(ROOT / ".venvs/zeroshot-onealign/lib/python3.10/site-packages"),
        str(ROOT / ".venvs/zeroshot-main/lib/python3.10/site-packages"),
    ]
    # Retain the optional-extension workaround from the successful IQA run.
    find_spec = importlib.util.find_spec

    def local_find_spec(name, package=None):
        if name.split(".")[0] == "flash_attn":
            return None
        return find_spec(name, package)

    importlib.util.find_spec = local_find_spec
    import onealign_native_a100 as native

    spec = json.loads((SETUP / "original_metadata/onealign_unseen_official_spec.json").read_text())
    spec["model"]["local_dir"] = str(
        TASK_ROOT / 'zhoujianjie/models/q-future__one-align/weights'
    )
    data = raw_dataset('onealign')
    spec["dataset"]["local_root"] = str(data)
    spec["dataset"]["manifest"] = str(
        SETUP / "original_metadata" / Path(spec["dataset"]["manifest"]).name
    )
    evaluator = SETUP / "native_sources/evaluation_audit/reference_code/Q-Align"
    spec["evaluator"]["local_dir"] = str(evaluator)
    spec["official_reference"] = {"livec": spec["official_reference"]["livec"]}
    native.SPEC_PATH = out / "source_iqa_spec.json"
    native.SPEC_PATH.write_text(json.dumps(spec, indent=2))
    _, _, errors = native.preflight()
    if errors:
        raise RuntimeError(errors)
    rows = json.loads((data / "test_jsons/livec.json").read_text())
    targets = [float(row["gt_score"]) for row in rows]
    if not all(0 <= score <= 100 for score in targets):
        raise ValueError("LIVE-C MOS must be on the 0–100 scale")
    config = {
        "model_id": MODEL, "checkpoint": spec["model"]["revision"], "dataset": "LIVE-C",
        "split": "Q-Align test_jsons/livec.json", "num_expected": len(rows),
        "dataset_revision": spec["dataset"]["revision"],
        "levels_low_to_high": LEVELS, "fixed_mos_boundaries": MOS_BOUNDS,
        "boundary_policy": "20, 40, 60, 80 belong to the higher bin",
        "prediction": "argmax of the five original quality-token logits",
        "comparison": "exact match against the human MOS bin",
        "protocol": spec["protocol"], "official_reference": None,
        "evaluation_kind": "engineering_baseline", "official_acceptance": False,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print("PREFLIGHT_MAPPING", json.dumps(config), flush=True)
    if args.preflight_only:
        return

    sys.path.insert(0, str(evaluator))
    import torch
    from PIL import Image, ImageFile
    from scipy.stats import spearmanr
    from q_align.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from q_align.conversation import conv_templates
    from q_align.mm_utils import get_model_name_from_path, tokenizer_image_token
    from q_align.model.builder import load_pretrained_model

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    model_path = str(Path(spec["model"]["local_dir"]).resolve())
    tokenizer, model, processor, _ = load_pretrained_model(
        model_path, None, get_model_name_from_path(model_path), False, False, device="cuda:0"
    )
    protocol = spec["protocol"]
    conversation = conv_templates[protocol["conversation_template"]].copy()
    conversation.append_message(conversation.roles[0], protocol["question"] + "\n" + DEFAULT_IMAGE_TOKEN)
    conversation.append_message(conversation.roles[1], None)
    prompt = conversation.get_prompt() + " " + protocol["answer_prefix"]
    ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
    score_ids = [tokens[1] for tokens in tokenizer(list(LEVELS))["input_ids"]]
    score_weights = torch.linspace(0, 1, len(LEVELS), device="cuda")
    padding_color = tuple(int(value * 255) for value in processor.image_mean)
    size = protocol["official_batch_size"]
    confusion = [[0] * len(LEVELS) for _ in LEVELS]
    continuous = []
    seconds = 0.0
    preds = out / "predictions.jsonl"
    with preds.open("w") as output, torch.inference_mode():
        for start in range(0, len(rows), size):
            batch = rows[start:start + size]
            images = []
            for row in batch:
                with Image.open(data / (row.get("image") or row["img_path"])) as source:
                    image = source.convert("RGB")
                width, height = image.size
                if width != height:
                    side = max(width, height)
                    padded = Image.new("RGB", (side, side), padding_color)
                    padded.paste(image, ((side - width) // 2, (side - height) // 2))
                    image = padded
                images.append(image)
            pixels = processor.preprocess(images, return_tensors="pt")["pixel_values"].half().cuda()
            torch.cuda.synchronize()
            tick = time.perf_counter()
            # Keep descending softmax order from the native evaluator.
            logits = model(ids.repeat(len(batch), 1), images=pixels)["logits"][:, -1, score_ids[::-1]].float()
            probabilities = torch.softmax(logits, dim=-1)
            scores = probabilities @ score_weights.flip(0)
            torch.cuda.synchronize()
            seconds += time.perf_counter() - tick
            continuous.extend(scores.tolist())
            for row, mos, raw, pred in zip(
                batch, targets[start:start + size], logits.flip(1).tolist(),
                (len(LEVELS) - 1 - logits.argmax(dim=1)).tolist()
            ):
                target = bisect_right(MOS_BOUNDS, mos)
                confusion[target][pred] += 1
                output.write(json.dumps({
                    "image": row.get("image") or row["img_path"], "mos": mos,
                    "target": LEVELS[target], "prediction": LEVELS[pred],
                    "logits_low_to_high": raw,
                }) + "\n")
            done = start + len(batch)
            if done % 64 == 0 or done == len(rows):
                output.flush()
                print("IMAGES", done, "/", len(rows), flush=True)
    total = sum(map(sum, confusion))
    if total != len(rows):
        raise RuntimeError(f"Incomplete predictions {total}/{len(rows)}")
    correct = sum(confusion[index][index] for index in range(len(LEVELS)))
    metrics = {
        **config, "status": "completed", "num_samples": total, "correct": correct,
        "top1_accuracy": correct / total, "confusion_matrix_actual_by_predicted": confusion,
        "srcc_from_same_forward": float(spearmanr(continuous, targets).statistic),
        "forward_total_seconds": seconds, "forward_ms_per_sample": 1000 * seconds / total,
        "prediction_path": str(preds), "config_path": str(out / "config.json"),
    }
    temporary = out / "metrics.json.tmp"
    temporary.write_text(json.dumps(metrics, indent=2))
    temporary.replace(out / "metrics.json")
    print("COMPLETED", MODEL, correct, total, metrics["top1_accuracy"], flush=True)


if __name__ == "__main__":
    main()
