"""Evaluate this TIPSv2 checkpoint using the restored ImageNet splits."""
from shared.dataset_paths import raw_dataset

import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import run_restored_top1_a100 as base

MODEL_DIR = Path(__file__).resolve().parents[2]
MODELS = ['google/tipsv2-l14']


def verify_split_metadata(evaluator, verify_split, folder, split, expected_rows):
    return verify_split(folder, split, expected_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != base.ROOT:
        parser.error("run from /data/model inference for GPU adaptation/zero-shot-classification/zhoujianjie")

    work = base.scoped(MODEL_DIR / "cache/imagenet1k_20nn")
    source = base.scoped(MODEL_DIR / "inference/source/evaluate_imagenet_knn_official.py")
    cache = base.scoped(work / "full_features")
    train = base.scoped(raw_dataset("imagenet1k_train"))
    validation = base.scoped(raw_dataset("imagenet1k_validation"))
    for split, folder in (("train", train), ("validation", validation)):
        for path in (folder / "data").glob(f"{split}-*.parquet"):
            base.scoped(path)
            base.scoped(folder / ".cache/huggingface/download/data" / (path.name + ".metadata"))

    for model in MODELS:
        target = base.weight_dir(model)
        link = work / "models" / model
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
        if link.resolve() != target.resolve():
            raise ValueError(f"Unexpected weight location for {model}")
        for path in (target / ".cache/huggingface/download").glob("*.metadata"):
            base.scoped(path)

    base.bootstrap()
    spec = importlib.util.spec_from_file_location("tipsv2_official_eval", source)
    evaluator = importlib.util.module_from_spec(spec)
    from transformers import PreTrainedModel

    loader_key_result = PreTrainedModel._fix_state_dict_key_on_load("layer_scale.gamma")
    evaluator_source = source.read_text(encoding="utf-8")
    if isinstance(loader_key_result, tuple):
        old_key_fix = "staticmethod(lambda key: key)"
        if evaluator_source.count(old_key_fix) != 1:
            raise RuntimeError("Expected TIPS LayerScale loading patch was not found")
        evaluator_source = evaluator_source.replace(old_key_fix, "staticmethod(lambda key: (key, False))")
    exec(compile(evaluator_source, str(source), "exec"), vars(evaluator))
    evaluator.ROOT = work
    evaluator.RESULT_ROOT = MODEL_DIR / "result/imagenet1k_20nn_full"
    evaluator.RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    evaluator.PREFLIGHT_PATH = evaluator.RESULT_ROOT / "preflight.json"

    original_verify_split = evaluator.verify_split

    def verify_split(folder, split, expected_rows):
        return verify_split_metadata(evaluator, original_verify_split, folder, split, expected_rows)

    evaluator.verify_split = verify_split
    evaluator.run_preflight(MODELS, train, validation, cache)
    if args.preflight_only:
        return 0

    import torch

    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("A100 CUDA device unavailable")
    failed = False
    for model in MODELS:
        print("START_TIPSV2", model, flush=True)
        args = SimpleNamespace(
            worker_model_id=model, train_root=train, val_root=validation, cache_root=cache,
            batch_size=None, decode_workers=8, query_batch_size=32, force_features=False,
        )
        failed = bool(evaluator.run_worker(args)) or failed
        gc.collect()
        torch.cuda.empty_cache()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
