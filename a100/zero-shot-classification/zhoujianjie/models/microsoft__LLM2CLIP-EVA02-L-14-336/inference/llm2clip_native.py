#!/usr/bin/env python3
"""Strict Urban1K evaluation for the official public LLM2CLIP checkpoint pair.

This intentionally evaluates the publisher's complete ``.pt`` checkpoint, not
the incomplete HF vision-only conversion stored in ``models/``. The publisher's
model card explicitly pairs this PyTorch checkpoint with the public Llama model.
"""

from __future__ import annotations
from shared.dataset_paths import raw_dataset

import argparse
import gc
import importlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[3])
OFFICIAL_REPO = ROOT / "environment_setup/native_sources/evaluation_audit/reference_code/LLM2CLIP"
OFFICIAL_CODE_COMMIT = "cba3b45ba3d9bdaaf8ad640156dedbdbcb60353a"
LLM2VEC_DYNAMIC_CODE = (
    ROOT / "environment_setup/native_sources/evaluation_audit/reference_code/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
)
LLM2VEC_DYNAMIC_REVISION = "1af5f3140c42ae4f708ee1cb2f87b3d036ebfe5f"
VISION_CHECKPOINT = (
    ROOT
    / "environment_setup/recovered_assets/original_checkpoints/LLM2CLIP-EVA02-L-14-336"
    / "LLM2CLIP-EVA02-L-14-336.pt"
)
VISION_REVISION = "e6a348e3b1448ff6e2b0f6b09c1b8e9343461e4b"
LLM_CHECKPOINT = (
    ROOT
    / "environment_setup/recovered_assets/original_checkpoints/LLM2CLIP-Llama-3-8B-Instruct-CC-Finetuned"
)
LLM_REVISION = "97f7d164a1eb89a79e344b21c7a1be7eee265d2e"
URBAN_ROOT = raw_dataset('urban1k')
# arXiv v1 Table 2: EVA02 ViT-L/14-336 + LLM2CLIP-60M.
OFFICIAL_I2T_R1 = 94.6
OFFICIAL_T2I_R1 = 95.9
OUTPUT = Path(__import__("os").environ["NATIVE_OUTPUT"]) / "metrics.json"


def fail(message: str) -> None:
    print(f"GPU_STATUS=HARD_FAIL_BEFORE_GPU reason={message}", flush=True)
    raise SystemExit(2)


def validate_checkpoint_inputs() -> None:
    if not VISION_CHECKPOINT.is_file():
        fail(f"missing original vision checkpoint: {VISION_CHECKPOINT}")
    required_llm = {
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
        "modeling_llama_encoder.py",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    missing_llm = sorted(name for name in required_llm if not (LLM_CHECKPOINT / name).is_file())
    if missing_llm:
        fail("paired LLM checkpoint incomplete: " + ",".join(missing_llm))
    try:
        index = json.loads((LLM_CHECKPOINT / "model.safetensors.index.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"invalid paired LLM index: {exc}")
    indexed_shards = set(index["weight_map"].values())
    if indexed_shards != {f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)}:
        fail("paired LLM index does not resolve to the expected four shards")
    dynamic_files = ("modeling_llama_encoder.py", "attn_mask_utils.py")
    for name in dynamic_files:
        path = LLM2VEC_DYNAMIC_CODE / name
        if not path.is_file():
            fail(f"pinned official LLM2Vec dynamic code missing or mismatched: {name}")
    commit = subprocess.check_output(
        ["git", "-C", str(OFFICIAL_REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != OFFICIAL_CODE_COMMIT:
        fail(f"official evaluator commit mismatch: {commit}")


def configure_vision_attention() -> str:
    """Use PyTorch SDPA when EVA-CLIP cannot load the xFormers extension."""
    from types import SimpleNamespace

    from eva_clip import eva_vit_model
    from torch.nn.functional import scaled_dot_product_attention

    if eva_vit_model.xops is not None:
        return "xformers"

    def memory_efficient_attention(query, key, value, *, p, scale):
        output = scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            dropout_p=p, scale=scale,
        )
        return output.transpose(1, 2).contiguous()

    eva_vit_model.xops = SimpleNamespace(memory_efficient_attention=memory_efficient_attention)
    print("EVA-CLIP vision attention uses PyTorch SDPA", flush=True)
    return "pytorch_sdpa"


def preflight() -> list[dict[str, str]]:
    mapping = [{
        "checkpoint": (
            f"microsoft/LLM2CLIP-EVA02-L-14-336@{VISION_REVISION}:"
            "LLM2CLIP-EVA02-L-14-336.pt"
        ),
        "paired_text_checkpoint": (
            "microsoft/LLM2CLIP-Llama-3-8B-Instruct-CC-Finetuned@"
            f"{LLM_REVISION}"
        ),
        "dataset_split": "Urban1K official evaluation-only 1,000 image-text pairs",
        "protocol": (
            "official LLM2CLIP code; EVA02-L/14 336px preprocessing; LLM2Vec "
            "mean pooling, max_length=512; normalized global retrieval"
        ),
        "metric_reference": "arXiv v1 Table 2, EVA02-L/14-336 + LLM2CLIP-60M: I2T Recall@1=94.6%; T2I Recall@1=95.9%",
        "checkpoint_pairing_source": "official microsoft/LLM2CLIP-EVA02-L-14-336 model card PyTorch retrieval usage",
    }]
    print("PREFLIGHT_MAPPING=" + json.dumps(mapping, ensure_ascii=False), flush=True)

    validate_checkpoint_inputs()
    images = sorted((URBAN_ROOT / "image").glob("*.jpg"))
    captions = sorted((URBAN_ROOT / "caption").glob("*.txt"))
    expected = {str(i) for i in range(1, 1001)}
    if len(images) != 1000 or {p.stem for p in images} != expected:
        fail("Urban1K image IDs are not exactly 1..1000")
    if len(captions) != 1000 or {p.stem for p in captions} != expected:
        fail("Urban1K caption IDs are not exactly 1..1000")
    print("GPU_STATUS=PREFLIGHT_PASS", flush=True)
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--llm-batch-size", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int, default=32)
    args = parser.parse_args()
    mapping = preflight()
    if args.preflight_only:
        return

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoConfig, AutoTokenizer

    sys.path.insert(0, str(OFFICIAL_REPO / "llm2clip"))
    from llm2vec import LLM2Vec
    sys.path.insert(0, str(LLM2VEC_DYNAMIC_CODE.parent))
    LlamaEncoderModel = importlib.import_module(
        "LLM2Vec-Meta-Llama-3-8B-Instruct-mntp.modeling_llama_encoder"
    ).LlamaEncoderModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required after successful preflight")

    captions = [
        (URBAN_ROOT / "caption" / f"{i}.txt").read_text(encoding="utf-8").splitlines()[0]
        for i in range(1, 1001)
    ]

    # Match the publisher's extract_eval_embedding.py exactly.
    llm_config = AutoConfig.from_pretrained(LLM_CHECKPOINT, trust_remote_code=True)
    llm_model = LlamaEncoderModel.from_pretrained(
        LLM_CHECKPOINT,
        torch_dtype=torch.bfloat16,
        config=llm_config,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(LLM_CHECKPOINT, local_files_only=True)
    llm_model.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    l2v = LLM2Vec(
        llm_model, tokenizer, pooling_mode="mean", max_length=512, doc_max_length=512
    )
    import time
    timings={}
    with torch.inference_mode():
        torch.cuda.synchronize();tick=time.perf_counter()
        torch.cuda.synchronize();tick=time.perf_counter()
        text_inputs = l2v.encode(
            captions,
            convert_to_tensor=True,
            batch_size=args.llm_batch_size,
            device="cuda",
        ).cpu()
    torch.cuda.synchronize();timings["text_encoding_seconds"]=time.perf_counter()-tick
    del l2v, llm_model
    gc.collect()
    torch.cuda.empty_cache()

    from eva_clip import create_model_and_transforms

    vision_attention = configure_vision_attention()
    model, _, preprocess = create_model_and_transforms(
        "EVA02-CLIP-L-14-336", force_custom_clip=True
    )
    state = torch.load(VISION_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()
    del state
    torch.cuda.synchronize();tick=time.perf_counter()
    image_features: list[torch.Tensor] = []
    text_features: list[torch.Tensor] = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for start in range(0, 1000, args.image_batch_size):
            end = min(start + args.image_batch_size, 1000)
            batch_images = torch.stack([
                preprocess(Image.open(URBAN_ROOT / "image" / f"{i}.jpg"))
                for i in range(start + 1, end + 1)
            ]).cuda()
            batch_text = text_inputs[start:end].to(device="cuda", dtype=torch.float16)
            image_features.append(F.normalize(model.encode_image(batch_images), dim=-1).cpu())
            text_features.append(F.normalize(model.encode_text(batch_text), dim=-1).cpu())

    torch.cuda.synchronize();timings["vision_and_text_projection_seconds"]=time.perf_counter()-tick
    (OUTPUT.parent/"timing.json").write_text(json.dumps({"num_samples":1000,**timings}))
    images = torch.cat(image_features).float()
    texts = torch.cat(text_features).float()
    scores = images @ texts.T
    i2t = (scores.argmax(dim=1) == torch.arange(1000)).float().mean().item() * 100
    t2i = (scores.argmax(dim=0) == torch.arange(1000)).float().mean().item() * 100
    torch.save({"image_features":images,"text_features":texts,"scores":scores,"i2t_predictions":scores.argmax(dim=1),"t2i_predictions":scores.argmax(dim=0)},OUTPUT.parent/"predictions.pt")
    relative_errors = {
        "I2T_R@1": abs(i2t - OFFICIAL_I2T_R1) / OFFICIAL_I2T_R1,
        "T2I_R@1": abs(t2i - OFFICIAL_T2I_R1) / OFFICIAL_T2I_R1,
    }
    accepted = all(value <= 0.05 for value in relative_errors.values())
    result = {
        "status": "accepted" if accepted else "failed",
        "mapping": mapping,
        "measured_percent": {"I2T_R@1": i2t, "T2I_R@1": t2i},
        "official_percent": {"I2T_R@1": OFFICIAL_I2T_R1, "T2I_R@1": OFFICIAL_T2I_R1},
        "relative_error": relative_errors,
        "acceptance_rule": "all mapped official metrics have relative error <= 5%",
        "vision_revision": VISION_REVISION,
        "llm_revision": LLM_REVISION,
        "llm2vec_dynamic_code_revision": LLM2VEC_DYNAMIC_REVISION,
        "official_code_commit": OFFICIAL_CODE_COMMIT,
        "torch_version": torch.__version__,
        "vision_attention_backend": vision_attention,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not accepted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
