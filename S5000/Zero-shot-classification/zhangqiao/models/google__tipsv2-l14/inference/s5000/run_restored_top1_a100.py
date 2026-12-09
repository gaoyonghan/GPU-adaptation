#!/usr/bin/env python3
"""Run the recovered models with their original classification diagnostics."""
from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
from shared.dataset_paths import raw_dataset, SHARED_DATASET_ROOT

import fcntl
import json
import os
import runpy
import sys
import traceback
import types
from pathlib import Path


ROOT = Path("/data/zhoujianjie")
SETUP = ROOT / "environment_setup"
SOURCES = Path(__file__).resolve().parents[1] / "source"
PROJECT = ROOT / "model_inference_for_GPU_adaptation"
RAW = PROJECT / "dataset/raw"
MODELS = TASK_ROOT / 'zhoujianjie/models'
CASHBOX_MODEL = "woweenie/open-clip-vit-h-nsfw-finetune"
GMP_MODEL = "zer0int/CLIP-GmP-ViT-L-14"
OTHER_MVT_MODELS = (
    "zer0int/CLIP-SAE-ViT-L-14",
    "zer0int/LongCLIP-GmP-ViT-L-14",
    "zer0int/LongCLIP-SAE-ViT-L-14",
)


def scoped(path):
    if not ((path.resolve().is_relative_to(ROOT) or path.resolve().is_relative_to(TASK_ROOT)) or path.resolve().is_relative_to(SHARED_DATASET_ROOT)):
        raise ValueError(f"Path outside A100 user directory: {path}")
    return path


def weight_dir(model_id):
    path = scoped(MODELS / model_id.replace("/", "__") / "weights")
    for entry in path.iterdir():
        scoped(entry)
    return path


def result_file(model_id, filename):
    return scoped(MODELS / model_id.replace("/", "__") / "result/recovered_classification_top1" / filename)


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = scoped(path.with_suffix(".json.part"))
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_evaluator(name, replacements=()):
    path = scoped(SOURCES / (name + ".py"))
    source = path.read_text()
    for previous, current in replacements:
        if previous not in source:
            raise RuntimeError(f"{name}: expected legacy path mapping is missing")
        source = source.replace(previous, current)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.weight_dir = weight_dir
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), vars(module))
    return module


def load_mvt_evaluators():
    data = scoped(raw_dataset("objectnet_mvt"))
    replacements = (('"/tmp/objectnet_mvt', '"' + str(data)),)
    gmp = load_evaluator("evaluate_zer0int_gmp_mvt_diagnostic", replacements)
    remaining = load_evaluator(
        "evaluate_zer0int_remaining_mvt_diagnostic",
        (*replacements, ('ROOT / "models" / model_id', "weight_dir(model_id)")),
    )
    gmp.ROOT = remaining.ROOT = ROOT
    for path in (data / "flash_data_release_2023.zip", gmp.DATA_ROOT / "cropped_images.zip",
                 gmp.CSV_PATH, gmp.IMAGE_ROOT):
        scoped(path)
    gmp.SOURCE_EVALUATOR = scoped(
        SOURCES / "reference_evidence/additional_routes/zer0int_current_eval_benchmark_zs_mvt_objectnet.py"
    )
    return gmp, remaining


def run_mvt():
    gmp, remaining = load_mvt_evaluators()
    gmp.MODEL_DIR = weight_dir(GMP_MODEL)
    for paths in gmp.VARIANTS.values():
        for key in ("weight", "source_weight"):
            paths[key] = scoped(gmp.MODEL_DIR / paths[key].name)
    receipt = json.loads(scoped(gmp.MODEL_DIR / "download_receipt.json").read_text())
    if receipt.get("revision") != "0b0bcd1f834709cca4b197dceacd9a04858077de":
        raise ValueError("CLIP-GmP revision differs from the recovered checkpoint")

    variants = list(gmp.VARIANTS)
    gmp_mapping, records, labels, images = gmp.preflight(variants)
    other_mapping, _, _, _ = remaining.preflight(list(OTHER_MVT_MODELS))
    for image in images.values():
        scoped(image)
    for model_id in OTHER_MVT_MODELS:
        scoped(weight_dir(model_id) / "model.safetensors")
    mappings = {row["model_id"]: row for row in other_mapping["model_to_dataset_to_reference"]}
    jobs = [(GMP_MODEL, variant) for variant in variants] + [(model_id, None) for model_id in OTHER_MVT_MODELS]
    status = True
    for model_id, variant in jobs:
        output = result_file(model_id, f"{variant}.json" if variant else "summary.json")
        try:
            if output.is_file() and json.loads(output.read_text()).get("status") == "completed_diagnostic_only":
                continue
            if variant:
                result = gmp.run_variant(variant, records, labels, images, 32)
                result["preflight"] = gmp_mapping
            else:
                result = remaining.run_model(model_id, mappings[model_id], records, labels, images, 32)
            result.update(
                model_id=model_id,
                classification_top1_percent=result["metrics"]["combined"]["unique_image_accuracy_percent"],
                strict_official_acceptance=False,
            )
            write_result(output, result)
            print("CLASSIFICATION_TOP1", model_id, variant or "default", result["classification_top1_percent"], flush=True)
        except Exception:
            traceback.print_exc()
            status = False
    return status


def load_cashbox_evaluator(files, output, preflight):
    cashbox = load_evaluator("evaluate_nsfw_cashbox_diagnostic")
    cashbox.DATASET_ROOT = scoped(raw_dataset("nsfw_cashbox_v6"))
    cashbox.b01.model_dir = weight_dir
    cashbox.OUT = output
    cashbox.PREFLIGHT = preflight

    legacy = scoped(MODELS.parent / "shared/legacy")
    if scoped(legacy / "validate_stage2_models.py").is_file() and str(legacy) not in sys.path:
        sys.path.append(str(legacy))

    verified = set()
    for item in files:
        shard = scoped(cashbox.DATASET_ROOT / item["path"])
        if shard.stat().st_size != item["size"]:
            raise ValueError(f"Cashbox shard size mismatch: {shard.name}")
        verified.add(shard)
    cashbox.metadata_revision = lambda path: cashbox.DATASET_REVISION if path in verified else None
    return cashbox


def run_cashbox(files):
    output = result_file(CASHBOX_MODEL, "summary.json")
    if output.is_file() and "classification_top1_percent" in json.loads(output.read_text()):
        return True
    cashbox = load_cashbox_evaluator(files, output, result_file(CASHBOX_MODEL, "preflight.json"))
    cashbox.main()
    result = json.loads(cashbox.OUT.read_text())
    result["classification_top1_percent"] = result["measured"]["policies"]["primary_explicitness"]["metrics"]["accuracy_percent"]
    write_result(cashbox.OUT, result)
    print("CLASSIFICATION_TOP1", CASHBOX_MODEL, result["classification_top1_percent"], flush=True)
    return True


def bootstrap():
    tmp = scoped(SETUP / "tmp")
    tmp.mkdir(exist_ok=True)
    cache = str(scoped(SETUP / "cache"))
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TMPDIR=str(tmp),
        HF_HOME=cache, XDG_CACHE_HOME=cache, TORCH_HOME=cache,
        PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
    )
    original_argv = sys.argv
    sys.argv = ["run_model.py", "--check-imports"]
    try:
        runpy.run_path(str(Path(__file__).with_name("run_model.py")), run_name="__main__")
    except SystemExit as error:
        if error.code:
            raise
    finally:
        sys.argv = original_argv
    sys.path[:0] = [str(scoped(SOURCES)), str(scoped(SOURCES.parent)), str(scoped(SETUP))]


def run_remote(files, *, cashbox_only=False):
    if Path.cwd().resolve() != ROOT:
        raise ValueError("Incorrect A100 work directory")
    print("A100_EVALUATION_SESSION_STARTED", flush=True)
    with scoped(SETUP / ".recovered_top1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bootstrap()
        completed = True
        jobs = (lambda: run_cashbox(files),) if cashbox_only else (run_mvt, lambda: run_cashbox(files))
        for run in jobs:
            try:
                completed = run() and completed
            except Exception:
                traceback.print_exc()
                completed = False
        return int(not completed)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--remote":
        raise SystemExit("Usage on A100: python run_restored_top1_a100.py --remote '<shard list JSON>'")
    sys.exit(run_remote(json.loads(sys.argv[2])))
