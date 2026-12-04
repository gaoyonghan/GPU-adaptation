"""Run the original COLIPRI evaluation on the restored, frozen CT-RATE volumes."""
from shared.dataset_paths import raw_dataset

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import run_restored_top1_a100 as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != base.ROOT:
        parser.error("run from /data/model inference for GPU adaptation/zero-shot-classification/zhoujianjie")

    dataset = base.scoped(raw_dataset("ctrate"))
    checkpoint = base.weight_dir("microsoft/colipri")
    dependency = base.scoped(checkpoint / "BiomedVLP-CXR-BERT-specialized")
    source = base.scoped(Path(__file__).resolve().parents[1] / "source/evaluate_colipri_ctrate_official.py")
    metadata = base.scoped(Path(__file__).resolve().parents[1] / "source/colipri_ctrate_official_preflight.json")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    spec = importlib.util.spec_from_file_location("colipri_official_eval", source)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.PREFLIGHT_PATH = metadata
    evaluator.LABELS_PATH = base.scoped(dataset / "multi_abnormality_labels/valid_predicted_labels.csv")
    evaluator.MODEL_PATH = base.scoped(checkpoint / "model.safetensors")
    evaluator.TEXT_MODEL_PATH = dependency

    preflight = evaluator.read_json(metadata)
    evaluator.print_mapping(preflight)
    material = preflight["official_mapping"]
    labels = evaluator.load_targets(material["protocol"]["labels"])
    records = preflight["provisional_manifest"]
    dependency_files = ("config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json",
                        "configuration_cxrbert.py", "modeling_cxrbert.py")
    for filename in dependency_files:
        if not base.scoped(dependency / filename).is_file():
            raise FileNotFoundError(dependency / filename)

    def local_volume(record):
        path = base.scoped(dataset / record["provisional_repo_path"].removeprefix("dataset/"))
        if path.stat().st_size != int(record["remote_bytes"]):
            raise ValueError(f"Restored volume size mismatch: {path}")
        return path

    if len(records) != 1551:
        raise ValueError("Frozen manifest must contain 1551 volumes")
    for record in records:
        local_volume(record)
        if record["provisional_lowest_reconstruction_id"] not in labels:
            raise ValueError("Frozen CT volume is missing its target labels")

    base.bootstrap()
    site = base.ROOT / ".venvs/zeroshot-colipri/lib/python3.10/site-packages"
    if not site.is_dir():
        raise FileNotFoundError(f"COLIPRI Python dependencies are missing: {site}")
    sys.path.insert(0, str(site))
    sys.path.insert(0, str(base.scoped(checkpoint / "src")))
    from colipri import get_model, get_processor
    import torch

    print("CT-RATE_LOCAL_PREFLIGHT_PASS 1551/1551", flush=True)
    if args.preflight_only:
        return
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("A100 CUDA device unavailable")

    work = Path(os.environ["ZERO_SHOT_OUTPUT_ROOT"]).resolve() / "native"
    evaluator.RESULT_ROOT = work
    evaluator.download_volume = local_volume
    evaluator.remove_streamed_volume = lambda path: None
    sys.argv = [str(source), "--stream-root", str(work / "runtime")]
    evaluator.main()


if __name__ == "__main__":
    main()
