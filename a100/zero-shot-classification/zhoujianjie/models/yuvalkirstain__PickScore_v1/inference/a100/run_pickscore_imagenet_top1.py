"""PickScore ImageNet-1K zero-shot classification for hardware comparison."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


ROOT = (Path(__file__).resolve().parents[4])
SETUP = ROOT / "environment_setup"
CODE_DIR = Path(__file__).resolve().parent
MODEL = "yuvalkirstain/PickScore_v1"
MODEL_REVISION = "a4e4367c6dfa7288a00c550414478f865b875800"
PROCESSOR_REVISION = "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
BATCH_SIZE = 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    sys.path[:0] = [
        str(CODE_DIR),
        str(SETUP),
        str(SETUP / "native_sources/evaluation_audit"),
        str(ROOT / ".venvs/zeroshot-main/lib/python3.10/site-packages"),
    ]
    find_spec = importlib.util.find_spec

    def local_find_spec(name, package=None):
        if name.split(".")[0] in {"flash_attn", "deepspeed", "transformer_engine"}:
            return None
        return find_spec(name, package)

    importlib.util.find_spec = local_find_spec
    import imagenet_native_a100 as imagenet

    pickscore = json.loads((CODE_DIR / "pickscore_spec.json").read_text())
    model_dir = Path(pickscore["model"]["local_dir"])
    processor_dir = Path(pickscore["processor"]["local_dir"])
    for key, directory, expected in (
        ("model", model_dir, MODEL_REVISION), ("processor", processor_dir, PROCESSOR_REVISION),
    ):
        if not directory.resolve().is_relative_to(ROOT):
            raise RuntimeError(f"{key} resolves outside the project")
        receipt = json.loads((directory / "download_receipt.json").read_text())
        if (receipt["model_id"], receipt["revision"]) != (pickscore[key]["model_id"], expected):
            raise RuntimeError(f"{key} receipt mismatch: {directory}")
    if pickscore["model"]["model_id"] != MODEL:
        raise RuntimeError("Wrong model ID in PickScore configuration")
    data = imagenet.verify_dataset()
    classes, templates = imagenet.protocol_text("clip_80")
    config = {
        "model_id": MODEL, "checkpoint": MODEL_REVISION,
        "processor_checkpoint": PROCESSOR_REVISION, "dataset": data,
        "class_names": classes, "prompt_templates": templates,
        "preprocessing": "Prior PickScore LAION CLIP-H AutoProcessor",
        "classifier": "Normalize each prompt embedding, average by class, normalize class vectors, cosine argmax",
        "precision": "Unchanged AutoModel weight loading, float32 normalized embeddings and cosine scores",
        "batch_size": BATCH_SIZE, "evaluation_kind": "engineering_baseline",
        "official_reference": None, "official_acceptance": False,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print("PREFLIGHT_MAPPING", MODEL, MODEL_REVISION, data["repo_id"], data["split"],
          data["rows_verified_from_parquet_metadata"], "reference=null; engineering only", flush=True)
    if args.preflight_only:
        return

    import torch
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval().cuda()
    processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    normalize = torch.nn.functional.normalize
    prompts = [template.format(name) for name in classes for template in templates]
    features = []
    with torch.inference_mode():
        for start in range(0, len(prompts), 128):
            tokens = processor(text=prompts[start:start + 128], truncation=True,
                               padding=True, max_length=77, return_tensors="pt").to("cuda")
            text_features = model.get_text_features(**tokens)
            features.append(normalize(text_features.float(), dim=-1))
            if start % 12800 == 0:
                print("PROMPTS", start, "/", len(prompts), flush=True)
        prompt_features = torch.cat(features).view(len(classes), len(templates), -1)
        classifier = normalize(prompt_features.mean(dim=1), dim=-1).T.contiguous()
        del features, prompt_features

    preds = out / "predictions.jsonl"
    total = correct = correct5 = 0
    seconds = 0.0
    with preds.open("w") as output, torch.inference_mode():
        for shard, images, targets in imagenet.parquet_batches(BATCH_SIZE):
            inputs = processor(images=images, return_tensors="pt").to("cuda")
            torch.cuda.synchronize()
            tick = time.perf_counter()
            image_features = model.get_image_features(**inputs)
            torch.cuda.synchronize()
            seconds += time.perf_counter() - tick
            scores = normalize(image_features.float(), dim=-1) @ classifier
            top5 = scores.topk(5, dim=1).indices.tolist()
            for target, rank in zip(targets, top5):
                output.write(json.dumps({
                    "sample_index": total, "shard": shard, "target": target,
                    "prediction": rank[0], "top5": rank,
                }) + "\n")
                total += 1
                correct += int(target == rank[0])
                correct5 += int(target in rank)
            if total % 1024 < BATCH_SIZE:
                output.flush()
                print("IMAGES", total, "/", data["rows_verified_from_parquet_metadata"], flush=True)
    expected = data["rows_verified_from_parquet_metadata"]
    if total != expected:
        raise RuntimeError(f"Incomplete predictions {total}/{expected}")
    metrics = {
        "status": "completed", "model_id": MODEL, "checkpoint": MODEL_REVISION,
        "dataset_name": "ILSVRC/imagenet-1k validation", "num_samples": total,
        "correct": correct, "top1_accuracy": correct / total, "top5_accuracy": correct5 / total,
        "forward_total_seconds": seconds, "forward_ms_per_sample": 1000 * seconds / total,
        "timing_scope": "CUDA synchronized image encoder forward only",
        "evaluation_kind": "engineering_baseline", "official_reference": None,
        "official_acceptance": False, "prediction_path": str(preds),
        "config_path": str(out / "config.json"),
    }
    temporary = out / "metrics.json.tmp"
    temporary.write_text(json.dumps(metrics, indent=2))
    temporary.replace(out / "metrics.json")
    print("COMPLETED", MODEL, correct, total, metrics["top1_accuracy"], flush=True)


if __name__ == "__main__":
    main()
