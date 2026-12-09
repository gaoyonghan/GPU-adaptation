"""Evaluate the released MetaCLIP 2 Worldwide H/14 on ImageNet-1K validation."""
from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
from shared.dataset_paths import raw_dataset, SHARED_DATASET_ROOT

import fcntl
import io
import json
import os
import runpy
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/data/zhoujianjie")
SETUP = ROOT / "environment_setup"
PROJECT = ROOT / "model_inference_for_GPU_adaptation"
MODEL = "facebook/metaclip-2-worldwide-huge-quickgelu"
REVISION = "c139061af7b10fdb2e754b60d2b1182a3d5526c2"
DATASET_REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
CODE_REVISION = "f47f7841f6a91cc5676729a3d125519393d87d1e"
WEIGHTS = TASK_ROOT / 'zhoujianjie/models' / MODEL.replace("/", "__") / "weights"
DATA = raw_dataset('imagenet1k_validation/data')
CODE = SETUP / "native_sources/evaluation_audit/reference_code/MetaCLIP"
MODEL_DIR = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("A100_RUN_DIR", MODEL_DIR / "result/imagenet1k_top1_run")).resolve()


def scoped(path):
    if not ((path.resolve().is_relative_to(ROOT) or path.resolve().is_relative_to(TASK_ROOT)) or path.resolve().is_relative_to(SHARED_DATASET_ROOT)):
        raise ValueError(f"Path outside the A100 project: {path}")
    return path


def bootstrap():
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
        HF_HOME=str(scoped(SETUP / "cache")), TMPDIR=str(scoped(SETUP / "tmp")),
        XDG_CACHE_HOME=str(scoped(SETUP / "cache")),
        PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
    )
    sys.path.insert(0, str(scoped(ROOT / ".venvs/zeroshot-main/lib/python3.10/site-packages")))
    runtime = scoped(MODEL_DIR / "cache/torch_runtime")
    if runtime.is_dir():
        sys.path.insert(0, str(runtime))
    sys.argv = ["run_model_metaclip2.py", "--check-imports"]
    try:
        runpy.run_path(str(Path(__file__).with_name(sys.argv[0])), run_name="__main__")
    except SystemExit as error:
        if error.code:
            raise


def preflight(pq):
    mapping = {
        "model_id": MODEL, "checkpoint_revision": REVISION,
        "published_name": "Meta CLIP 2 H/14(224) Worldwide 29B",
        "dataset": "ILSVRC/imagenet-1k", "revision": DATASET_REVISION, "split": "validation",
        "test_images": 50000, "metric": "zero-shot single-label Top-1 accuracy",
        "reference_percent": 81.3, "reference": "Meta CLIP 2 (NeurIPS 2025), Table 1, IN val",
        "reference_url": "https://papers.neurips.cc/paper_files/paper/2025/file/449fb670956a93b3d4d95167f72093e1-Paper-Conference.pdf",
        "protocol": "Original MetaCLIP ImageNet class names, 80 templates and 224px validation transform; normalized text ensemble and cosine argmax",
        "code_revision": CODE_REVISION, "adapter": "Published Hugging Face conversion using the existing bfloat16 SDPA runtime",
    }
    print("PREFLIGHT MAPPING", json.dumps(mapping), flush=True)
    receipt = json.loads(scoped(WEIGHTS / "download_receipt.json").read_text())
    if (receipt["model_id"], receipt["revision"]) != (MODEL, REVISION):
        raise ValueError("Unexpected checkpoint receipt")
    if 'corresponds to "ViT-H-14-quickgelu-worldwide"' not in scoped(WEIGHTS / "README.md").read_text():
        raise ValueError("Model card does not identify the original MetaCLIP 2 variant")
    checkpoint = {}
    for name in receipt["files"]:
        data = scoped(WEIGHTS / name)
        revision = scoped(WEIGHTS / ".cache/huggingface/download" / (name + ".metadata")).read_text().splitlines()[0]
        if revision != REVISION:
            raise ValueError(f"Checkpoint file revision differs: {name}")
    commit = subprocess.check_output(["git", "-C", str(scoped(CODE)), "rev-parse", "HEAD"], text=True).strip()
    if commit != CODE_REVISION:
        raise ValueError(f"Unexpected upstream source revision: {commit}")
    for relative in ("src/training/imagenet_zeroshot_data.py", "src/mini_clip/transform.py"):
        path = scoped(CODE / relative)
        original = subprocess.check_output(["git", "-C", str(CODE), "show", f"{CODE_REVISION}:{relative}"])
        if path.read_bytes() != original:
            raise ValueError(f"Modified upstream reference: {relative}")

    counts = Counter()
    shards = []
    for index in range(14):
        name = f"validation-{index:05d}-of-00014.parquet"
        file = scoped(DATA / name)
        version, expected, *_ = scoped(SETUP / "imagenet_frozen_metadata" / (name + ".metadata")).read_text().splitlines()
        print("VERIFY_SHARD", name, flush=True)
        if version != DATASET_REVISION:
            raise ValueError(f"ImageNet validation revision differs: {name}")
        for batch in pq.ParquetFile(file).iter_batches(columns=["label"]):
            counts.update(batch.column(0).to_pylist())
        shards.append(file)
    if counts != dict.fromkeys(range(1000), 50):
        raise ValueError("Expected 50 images per each of the 1,000 ImageNet labels")
    mapping.update(checkpoint_files=checkpoint, )
    (WORK / "preflight.json").write_text(json.dumps(mapping, indent=2) + "\n")
    print("PREFLIGHT PASSED", flush=True)
    return mapping, shards


def run(torch, pq, mapping, shards):
    from PIL import Image
    from transformers import AutoModel, AutoTokenizer

    official = runpy.run_path(str(scoped(CODE / "src/training/imagenet_zeroshot_data.py")))
    classes = official["imagenet_classnames"]
    templates = official["openai_imagenet_template"]
    if (len(classes), len(templates)) != (1000, 80):
        raise ValueError("Unexpected upstream class names or prompts")
    transform = runpy.run_path(str(scoped(CODE / "src/mini_clip/transform.py")))["image_transform"](224, is_train=False)
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    model = AutoModel.from_pretrained(
        WEIGHTS, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().cuda()
    normalize = torch.nn.functional.normalize

    def image_tensor(value):
        with Image.open(io.BytesIO(value["bytes"])) as image:
            return transform(image)

    with torch.inference_mode():
        vectors = []
        for first in range(0, len(classes), 4):
            prompts = [t(c) for c in classes[first:first + 4] for t in templates]
            tokens = tokenizer(
                prompts, padding="max_length", truncation=True,
                max_length=model.config.text_config.max_position_embeddings, return_tensors="pt",
            ).to("cuda")
            text = model.get_text_features(**tokens).pooler_output.float()
            vectors.append(normalize(text, dim=-1).reshape(-1, 80, text.shape[-1]).mean(dim=1))
            if (first + 4) % 100 == 0:
                print("CLASS_PROMPTS", first + 4, "/", len(classes), flush=True)
        classifier = normalize(torch.cat(vectors), dim=-1)
        if not torch.isfinite(classifier).all().item():
            raise ValueError("Invalid features in classifier")
        correct = top5_correct = seen = 0
        forward_seconds = 0.0
        with ThreadPoolExecutor(max_workers=8) as executor, (WORK / "predictions.jsonl.part").open("w") as stream:
            for shard in shards:
                for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=["image", "label"]):
                    images = torch.stack(list(executor.map(image_tensor, batch.column(0).to_pylist())))
                    targets = torch.tensor(batch.column(1).to_pylist(), dtype=torch.int64)
                    images = images.to("cuda", dtype=torch.bfloat16)
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    features = model.get_image_features(pixel_values=images).pooler_output.float()
                    torch.cuda.synchronize()
                    forward_seconds += time.perf_counter() - tick
                    if not torch.isfinite(features).all().item():
                        raise ValueError(f"Invalid image features in {shard.name}")
                    top5 = (normalize(features, dim=-1) @ classifier.T).topk(5, dim=-1).indices.cpu()
                    correct += int((top5[:, 0] == targets).sum())
                    top5_correct += int((top5 == targets[:, None]).any(dim=1).sum())
                    for expected, predictions in zip(targets.tolist(), top5.tolist()):
                        stream.write(json.dumps({"index": seen, "target": expected, "top1": predictions[0], "top5": predictions}) + "\n")
                        seen += 1
                print("PREDICTED", seen, "/ 50000", flush=True)
    if seen != 50000:
        raise ValueError(f"Expected 50,000 predictions, got {seen}")
    (WORK / "predictions.jsonl.part").replace(WORK / "predictions.jsonl")
    result = {
        "status": "completed", "mapping": mapping, "num_samples": seen, "correct": correct,
        "top1_percent": 100 * correct / seen, "top5_percent": 100 * top5_correct / seen,
        "forward_total_seconds": forward_seconds, "forward_ms_per_sample": 1000 * forward_seconds / seen,
        
    }
    (WORK / "metrics.json.part").write_text(json.dumps(result, indent=2) + "\n")
    (WORK / "metrics.json.part").replace(WORK / "metrics.json")
    print("COMPLETED", result["top1_percent"], "Top-1", flush=True)


def main():
    if Path.cwd() != ROOT:
        raise RuntimeError(f"Run from {ROOT}")
    scoped(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (WORK / "metrics.json").is_file():
            return
        bootstrap()
        import pyarrow.parquet as pq
        import torch

        mapping, shards = preflight(pq)
        if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected A100")
        torch.backends.cuda.matmul.allow_tf32 = False
        run(torch, pq, mapping, shards)


if __name__ == "__main__":
    main()
