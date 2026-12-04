"""Run the frozen PubMedCLIP and DanbooruCLIP retrieval diagnostics on A100."""
from shared.dataset_paths import raw_dataset

import argparse
from collections import defaultdict
import json
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import run_restored_top1_a100 as base
from measure_missing_latency_a100 import ImageForwardTimer



def frozen_json(path):
    return json.loads(base.scoped(path).read_text())



def verified_restored_files(work, dataset, group, revision):
    evidence = json.loads((work / "restored_file_hashes.json").read_text())
    manifest = evidence[group]
    if manifest["revision"] != revision:
        raise ValueError(f"Unexpected restored dataset revision: {group}")
    verified = set()
    for filename, attributes in manifest["files"].items():
        path = base.scoped(dataset / filename)
        expected_size = attributes[0]
        if not path.is_file() or path.stat().st_size != expected_size:
            raise ValueError(f"Restored file missing or size mismatch: {path}")
        verified.add(path)
    return verified


def pubmed(work, preflight_only):
    import pyarrow.parquet as pq
    import torch

    evaluator = base.load_evaluator("evaluate_pubmedclip_roco_seeded_diagnostic")
    evaluator.ROOT = work
    dataset = base.scoped(raw_dataset("pubmedclip_roco_radiology"))
    verified_shards = verified_restored_files(work, dataset, "roco", evaluator.DATASET_REVISION)
    evaluator.DATA_ROOT = base.scoped(work / "roco")
    for shard in verified_shards:
        relative = shard.relative_to(dataset)
        link = base.scoped(evaluator.DATA_ROOT / relative)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(shard)
        if link.resolve() != shard.resolve():
            raise ValueError(f"Unexpected ROCO shard link: {link}")
        metadata = base.scoped(evaluator.DATA_ROOT / ".cache/huggingface/download" / f"{relative}.metadata")
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(f"{evaluator.DATASET_REVISION}\n")
    evaluator.MODEL_DIR = base.weight_dir(evaluator.MODEL_ID)
    evaluator.PAPER_TEXT = base.scoped(work / "pubmedclip_eacl2023.txt")
    evaluator.REFERENCE_CODE = base.scoped(base.SOURCES / "reference_code/PubMedCLIP/PubMedCLIP")
    evaluator.OUTPUT = work / "pubmed_summary.json"
    path = base.SETUP / "pubmedclip_original_sample_manifest.json"
    frozen = frozen_json(path)
    rows = frozen["rows"]
    if len(rows) != evaluator.SAMPLE_ROWS or any(row["sample_position"] != i for i, row in enumerate(rows)):
        raise ValueError("Invalid fixed ROCO sample positions")
    index_to_id = {row["global_train_index"]: row["image_id"] for row in rows}
    if len(index_to_id) != evaluator.SAMPLE_ROWS:
        raise ValueError("Duplicate index in frozen ROCO samples")

    for shard in (evaluator.DATA_ROOT / "data").glob("train-*.parquet"):
        base.scoped(shard)
        base.scoped(evaluator.DATA_ROOT / ".cache/huggingface/download/data" / f"{shard.name}.metadata")
    base.scoped(work / "evaluation_audit/pubmedclip_checkpoint_conversion_evidence.json")
    mapping, layout = evaluator.preflight(evaluator.DATA_ROOT, frozen["seed"])
    reference = mapping["model_to_dataset_to_reference"]
    for shard in layout:
        start = shard["start"]
        ids = pq.read_table(shard["path"], columns=["image_id"]).column(0)
        for index in range(start, start + shard["rows"]):
            if index in index_to_id and ids[index - start].as_py() != index_to_id[index]:
                raise ValueError(f"ROCO image_id mismatch at fixed index {index}")
    print("ROCO_FROZEN_PREFLIGHT_PASS 10000/10000", flush=True)
    if preflight_only:
        return 0

    timer = ImageForwardTimer(torch)
    adapter_type = evaluator.Adapter

    def timed_adapter():
        adapter = adapter_type()
        timer.attach(adapter.model, "get_image_features")
        return adapter

    # Read the exact original sequence from the pinned manifest.
    with patch.object(evaluator, "Adapter", timed_adapter):
        image_features, text_features, verified = evaluator.extract_embeddings(layout, list(index_to_id), 32)
    if verified != rows:
        raise ValueError("Evaluated ROCO rows differ from the frozen sample")
    result = {
        "status": "completed_diagnostic_only",
        "strict_official_acceptance": False,
        "model_id": evaluator.MODEL_ID,
        "seed": frozen["seed"],
        "preflight": mapping,
        "metrics_by_candidate_batch_size": evaluator.evaluate(image_features, text_features),
        "finished_at": evaluator.now(),
        **timer.summary(evaluator.SAMPLE_ROWS),
    }
    evaluator.atomic_json(evaluator.OUTPUT, result)
    return 0


def danbooru(work, preflight_only):
    import torch

    evaluator = base.load_evaluator("evaluate_danbooru_recent_tags_diagnostic")
    evaluator.DATASET_ROOT = base.scoped(raw_dataset("danbooru_temporal"))
    evaluator.IMAGE_ARCHIVES = [
        base.scoped(evaluator.DATASET_ROOT / "recent" / f"data-{i:04d}.tar") for i in range(1000, 1016)
    ]
    evaluator.METADATA_TAIL = base.scoped(evaluator.DATASET_ROOT / "metadata/posts_tail_256m.json.part")
    evaluator.PREFLIGHT = work / "danbooru_preflight.json"
    evaluator.OUT = work / "danbooru_summary.json"
    evaluator.b01.model_dir = base.weight_dir
    path = base.SETUP / "danbooru_recent_manifest_seed20260910_n512.json"
    manifest = frozen_json(path)
    samples = manifest["samples"]
    if len(samples) != evaluator.TARGET_SAMPLES or len({row["post_id"] for row in samples}) != len(samples):
        raise ValueError("Danbooru fixed manifest has duplicate or missing examples")
    verified_archives = verified_restored_files(work, evaluator.DATASET_ROOT, "danbooru", evaluator.DATASET_REVISION)
    evaluator.download_metadata_revision = lambda path: evaluator.DATASET_REVISION if path in verified_archives else None
    evaluator.preflight()

    archives = {path.name: path for path in evaluator.IMAGE_ARCHIVES}
    grouped = defaultdict(list)
    for sample in samples:
        archive = archives[Path(sample["image_archive"]).name]
        grouped[archive].append(sample)
        sample["image_archive"] = str(archive)
    for archive, group in grouped.items():
        with tarfile.open(archive, "r:") as stream:
            for sample in group:
                member = stream.getmember(sample["image_member"])
                if not member.isfile() or member.size != sample["image_size_bytes"]:
                    raise ValueError(f"Danbooru fixed TAR member mismatch in {archive.name}")
    print("DANBOORU_FROZEN_PREFLIGHT_PASS 512/512", flush=True)
    if preflight_only:
        return 0

    evaluator.MANIFEST = work / "danbooru_mapped_manifest.json"
    evaluator.atomic_json(evaluator.MANIFEST, manifest)
    timer = ImageForwardTimer(torch)
    adapter_type = evaluator.b01.TransformersAdapter

    def timed_adapter(model_id):
        adapter = adapter_type(model_id)
        if model_id == evaluator.MODEL_ID:
            timer.attach(adapter.model, "get_image_features")
        return adapter

    with patch.object(evaluator.b01, "TransformersAdapter", timed_adapter):
        evaluator.main()
    result = json.loads(evaluator.OUT.read_text())
    result.update(timer.summary(evaluator.TARGET_SAMPLES))
    result["python_hash_seed"] = 0
    result["historical_tag_tie_order_available"] = False
    evaluator.atomic_json(evaluator.OUT, result)
    return 0


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("pubmed", "danbooru"))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != base.ROOT:
        parser.error("run from /data/model inference for GPU adaptation/zero-shot-classification/zhoujianjie")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("start Python with PYTHONHASHSEED=0")
    base.bootstrap()
    work = base.scoped(Path(__file__).resolve().parent)
    if not args.preflight_only:
        import torch
        if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("A100 CUDA device unavailable")
        torch.set_num_threads(4)
    runners = {"pubmed": pubmed, "danbooru": danbooru}
    return runners[args.model](work, args.preflight_only)


if __name__ == "__main__":
    raise SystemExit(main())
