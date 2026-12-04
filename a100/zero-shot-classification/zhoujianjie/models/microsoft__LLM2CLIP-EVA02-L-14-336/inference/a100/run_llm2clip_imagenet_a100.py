"""Run the approved LLM2CLIP ImageNet engineering classification baseline."""
from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
from shared.dataset_paths import raw_dataset, SHARED_DATASET_ROOT

import fcntl
import gc
import importlib
import importlib.util
import io
import json
import os
import runpy
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[4])
MODEL_DIR = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("A100_RUN_DIR", MODEL_DIR / "result/imagenet1k_top1_run")).resolve()
PROJECT = ROOT.parents[1]
SETUP = ROOT / "environment_setup"
MODEL = "microsoft/LLM2CLIP-EVA02-L-14-336"
TEMPLATE = "a photo of the {}"
META_PREFLIGHT = MODEL_DIR / "inference/source/metaclip2_imagenet_preflight.json"
META_CODE = SETUP / "native_sources/evaluation_audit/reference_code/MetaCLIP"
DATASET = raw_dataset('imagenet1k_validation/data')


def scoped(path):
    if not ((path.resolve().is_relative_to(ROOT) or path.resolve().is_relative_to(TASK_ROOT)) or path.resolve().is_relative_to(SHARED_DATASET_ROOT)):
        raise ValueError(f"Path outside A100 project: {path}")
    return path


def bootstrap():
    sites = ROOT / ".venvs"
    sys.path[:0] = [str(scoped(path)) for path in (
        sites / "zeroshot-llm2clip/lib/python3.10/site-packages",
        sites / "zeroshot-mme5/lib/python3.10/site-packages",
        MODEL_DIR / "cache/torch_runtime",
        sites / "zeroshot-main/lib/python3.10/site-packages",
    )]
    os.environ.update(
        NATIVE_OUTPUT=str(WORK), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0",
        HF_HOME=str(WORK / "cache/hf"), HF_MODULES_CACHE=str(WORK / "cache/hf/modules"),
        TMPDIR=str(WORK / "tmp"), XDG_CACHE_HOME=str(WORK / "cache"),
        TORCH_HOME=str(WORK / "cache/torch"), PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
        TOKENIZERS_PARALLELISM="false",
    )
    sys.modules["apex"] = None
    find_spec = importlib.util.find_spec

    def available(name, package=None):
        # This native route loads BF16/FP16 weights and uses ordinary PyTorch layers.
        if name.split(".")[0] in {"flash_attn", "deepspeed", "transformer_engine", "bitsandbytes"}:
            return None
        return find_spec(name, package)

    importlib.util.find_spec = available


def original_evaluator():
    source = scoped(TASK_ROOT / 'zhoujianjie/models' / MODEL.replace("/", "__")
                    / "inference/llm2clip_native.py")
    spec = importlib.util.spec_from_file_location("llm2clip_original", source)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def preflight(native, pq):
    dataset_revision = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
    mapping = {
        "model_id": MODEL, "vision_checkpoint_revision": native.VISION_REVISION,
        "text_checkpoint_revision": native.LLM_REVISION, "code_revision": native.OFFICIAL_CODE_COMMIT,
        "dataset": "ILSVRC/imagenet-1k", "dataset_revision": dataset_revision,
        "split": "validation", "samples": 50000, "classes": 1000, "prompt": TEMPLATE,
        "image_preprocessing": "Publisher EVA02-CLIP-L-14-336 validation transform",
        "classifier": "LLM2Vec mean pooling, EVA-CLIP text projection, L2 normalized cosine argmax",
        "metric": "single-label zero-shot image classification Top-1",
        "official_top1_reference_percent": None, "evaluation_kind": "user_approved_engineering_baseline",
    }
    print("ENGINEERING_MAPPING", json.dumps(mapping), flush=True)
    native.validate_checkpoint_inputs()
    file = scoped(META_CODE / "src/training/imagenet_zeroshot_data.py")
    reference = json.loads(scoped(META_PREFLIGHT).read_text())
    labels = runpy.run_path(str(file))["imagenet_classnames"]
    if len(labels) != 1000:
        raise ValueError("Expected exactly 1,000 class names")
    counts = Counter()
    shards = []
    for i in range(14):
        name = f"validation-{i:05d}-of-00014.parquet"
        shard = scoped(DATASET / name)
        version, expected, *_ = scoped(SETUP / "imagenet_frozen_metadata" / (name + ".metadata")).read_text().splitlines()
        print("VERIFY_SHARD", name, flush=True)
        if version != dataset_revision:
            raise ValueError(f"ImageNet validation revision differs: {name}")
        for batch in pq.ParquetFile(shard).iter_batches(columns=["label"]):
            counts.update(batch.column(0).to_pylist())
        shards.append(shard)
    if counts != dict.fromkeys(range(1000), 50):
        raise ValueError("ImageNet label histogram differs")
    (WORK / "preflight.json").write_text(json.dumps(mapping, indent=2) + "\n")
    print("PREFLIGHT PASSED", flush=True)
    return mapping, labels, shards


def evaluate(native, torch, pq, mapping, labels, shards):
    from PIL import Image
    from transformers import AutoConfig, AutoTokenizer

    sys.path.insert(0, str(scoped(native.OFFICIAL_REPO / "llm2clip")))
    from llm2vec import LLM2Vec
    from eva_clip import create_model_and_transforms

    sys.path.insert(0, str(scoped(native.LLM2VEC_DYNAMIC_CODE.parent)))
    llama_module = importlib.import_module("LLM2Vec-Meta-Llama-3-8B-Instruct-mntp.modeling_llama_encoder")
    config = AutoConfig.from_pretrained(native.LLM_CHECKPOINT, trust_remote_code=True, local_files_only=True)
    llama = llama_module.LlamaEncoderModel.from_pretrained(
        native.LLM_CHECKPOINT, torch_dtype=torch.bfloat16, config=config, local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(native.LLM_CHECKPOINT, local_files_only=True)
    llama.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    encoder = LLM2Vec(llama, tokenizer, pooling_mode="mean", max_length=512, doc_max_length=512)
    print("ENCODING_1000_CLASSES", flush=True)
    with torch.inference_mode():
        text_inputs = encoder.encode(
            [TEMPLATE.format(label) for label in labels], convert_to_tensor=True, batch_size=8, device="cuda",
        ).cpu()
    del encoder, llama
    gc.collect()
    torch.cuda.empty_cache()

    vision_attention = native.configure_vision_attention()
    model, _, preprocess = create_model_and_transforms("EVA02-CLIP-L-14-336", force_custom_clip=True)
    state = torch.load(native.VISION_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model = model.cuda().eval()
    normalize = torch.nn.functional.normalize

    def image_tensor(value):
        with Image.open(io.BytesIO(value["bytes"])) as image:
            return preprocess(image)

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        classifier = normalize(model.encode_text(text_inputs.to(device="cuda", dtype=torch.float16)).float(), dim=-1)
    if not torch.isfinite(classifier).all().item():
        raise ValueError("Invalid text features")
    correct = top5_correct = seen = 0
    forward_seconds = 0.0
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as pool, (WORK / "predictions.jsonl.part").open("w") as out:
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=32, columns=["image", "label"]):
                images = torch.stack(list(pool.map(image_tensor, batch.column(0).to_pylist()))).cuda()
                targets = torch.tensor(batch.column(1).to_pylist(), dtype=torch.int64)
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    encoded = model.encode_image(images)
                torch.cuda.synchronize()
                forward_seconds += time.perf_counter() - start
                if not torch.isfinite(encoded).all().item():
                    raise ValueError(f"Invalid image features in {shard.name}")
                top5 = (normalize(encoded.float(), dim=-1) @ classifier.T).topk(5, dim=-1).indices.cpu()
                correct += int((top5[:, 0] == targets).sum())
                top5_correct += int((top5 == targets[:, None]).any(dim=1).sum())
                for target, predicted in zip(targets.tolist(), top5.tolist()):
                    out.write(json.dumps({"index": seen, "target": target, "top1": predicted[0], "top5": predicted}) + "\n")
                    seen += 1
            print(f"PREDICTED {seen} / 50000", flush=True)
    if seen != 50000:
        raise ValueError(f"Expected 50,000 predictions, got {seen}")
    prediction = WORK / "predictions.jsonl"
    (WORK / "predictions.jsonl.part").replace(prediction)
    result = {
        "status": "completed", "mapping": mapping, "num_samples": seen, "correct": correct,
        "top1_percent": 100 * correct / seen, "top5_percent": 100 * top5_correct / seen,
        "forward_total_seconds": forward_seconds, "forward_ms_per_sample": 1000 * forward_seconds / seen,
        "torch_version": torch.__version__,
        "vision_attention_backend": vision_attention,
        "engineering_baseline": True, "strict_official_acceptance": False,
    }
    (WORK / "metrics.json.part").write_text(json.dumps(result, indent=2) + "\n")
    (WORK / "metrics.json.part").replace(WORK / "metrics.json")
    print("COMPLETED", result["top1_percent"], "Top-1", flush=True)


def main():
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f"Run from {ROOT}")
    scoped(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (WORK / "metrics.json").is_file():
            return
        (WORK / "tmp").mkdir(exist_ok=True)
        bootstrap()
        import pyarrow.parquet as pq
        import torch

        native = original_evaluator()
        mapping, labels, shards = preflight(native, pq)
        if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected A100")
        torch.backends.cuda.matmul.allow_tf32 = False
        evaluate(native, torch, pq, mapping, labels, shards)


if __name__ == "__main__":
    main()
