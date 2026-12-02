"""Launch each model's preserved A100 evaluator from its model directory."""
from shared.dataset_paths import raw_dataset
from shared.project_paths import EXTERNAL_ROOT

import argparse
import ast
from collections import OrderedDict
import copy
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys


CONTRIBUTOR = Path(__file__).resolve().parents[1]
PROJECT = CONTRIBUTOR.parents[1]
ROOT = EXTERNAL_ROOT
SETUP = ROOT / "environment_setup"
SOURCES = SETUP / "native_sources/evaluation_audit"
MODELS = CONTRIBUTOR / "models"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_native(model_dir, name):
    directory = model_dir / "inference/a100"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location(Path(name).stem, directory / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bootstrap(model_dir, environment="zeroshot-main"):
    os.environ.update(USE_TF="0", USE_FLAX="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if environment == "zeroshot-main":
        previous = sys.argv
        sys.argv = ["bootstrap", "--check-imports"]
        try:
            runpy.run_path(str(SETUP / "run_model.py"), run_name="__main__")
        except SystemExit as error:
            if error.code:
                raise
        finally:
            sys.argv = previous
    else:
        for name in ("zeroshot-main", environment):
            sys.path.insert(0, str(ROOT / ".venvs" / name / "lib/python3.10/site-packages"))
        original = importlib.util.find_spec

        def find_spec(name, package=None):
            if name.split(".")[0] == "flash_attn":
                return None
            return original(name, package)

        importlib.util.find_spec = find_spec
    sys.path[:0] = [str(model_dir / "inference/a100"), str(SETUP), str(SOURCES)]


def require_success(code):
    if code:
        raise RuntimeError(f"Native evaluator returned {code}")


def run_direct(model_dir, config, output):
    entry = model_dir / config["current_evaluation"]["evaluator"]
    arguments = config["native_entry"]["arguments"]
    sys.argv = [str(entry)] + [value.format(model_id=config["model_id"], output=str(output))
                               for value in arguments]
    sys.path.insert(0, str(entry.parent))
    runpy.run_path(str(entry), run_name="__main__")


def run_chinese(model_dir, config, output):
    bootstrap(model_dir)
    native = load_native(model_dir, "chinese_native_a100.py")
    model_id = config["model_id"]
    for dataset in native.DATASETS:
        native.preflight(model_id, dataset)
    for dataset in native.DATASETS:
        native.evaluate(model_id, dataset, 64)


def run_pe(model_dir, config, output):
    bootstrap(model_dir)
    native = load_native(model_dir, "pe_native_a100.py")
    sys.path[:0] = [str(native.REFERENCE), str(native.REFERENCE / "apps/pe")]
    model_id = config["model_id"]
    if not native.MODELS[model_id]["checkpoint"].is_file():
        raise FileNotFoundError(native.MODELS[model_id]["checkpoint"])
    native.load_protocol()
    result = native.evaluate_one(model_id, 0)
    if result["status"] != "passed":
        raise RuntimeError(f"PE evaluation failed: {result}")


def run_rsicd(model_dir, config, output):
    bootstrap(model_dir)
    native = load_native(model_dir, "evaluate_clip_rsicd_a100.py")
    receipt = read_json(model_dir / "weights/download_receipt.json")
    if (receipt.get("revision") or receipt.get("resolved_revision")) != config["revision"]:
        raise ValueError("RSICD checkpoint revision mismatch")
    manifest = read_json(native.MANIFEST)
    for record in manifest["records"]:
        if not (native.IMAGES / record["filename"]).is_file():
            raise FileNotFoundError(native.IMAGES / record["filename"])
    sys.argv = ["rsicd", "--model-id", config["model_id"], "--workers", "0", "--batch-size", "32"]
    require_success(native.main())


def run_imagenet_remaining(model_dir, config, output):
    bootstrap(model_dir)
    import evaluate_b01 as legacy

    native = load_native(model_dir, "imagenet_native_a100.py")
    sys.modules["evaluate_imagenet1k_official"] = native
    legacy.model_dir = lambda model_id: MODELS / model_id.replace("/", "__") / "weights"
    model_id = config["model_id"]
    if model_id.startswith("Xenova/"):
        onnx = load_native(model_dir, "xenova_native_a100.py")
        onnx.OUT = output / "metrics.json"
        sys.argv = ["xenova"]
        require_success(onnx.main())
        return
    proof = read_json(SETUP / "original_metadata/philschmid_openai_clip_equivalence.json")
    checks = proof.get("artifact_checks", {})
    if (proof.get("status") != "passed"
            or proof.get("fork_model") != f"{model_id}@{config['revision']}"
            or not checks.get("tensor_key_sets_equal")
            or checks.get("tensor_value_mismatch_count") != 0
            or not all(checks.get(name) for name in (
                "preprocessor_byte_identical", "tokenizer_json_byte_identical",
                "merges_byte_identical", "vocab_byte_identical"))):
        raise ValueError("Checkpoint equivalence evidence does not match the configured model")
    native.claim_spec.MODEL_SPECS[model_id] = copy.deepcopy(
        native.claim_spec.MODEL_SPECS["openai/clip-vit-base-patch32"]
    )
    args = argparse.Namespace(worker_model_id=model_id, worker_backend="Transformers AutoModel/AutoProcessor",
                              worker_output=output / "metrics.json", batch_size=32, text_batch_size=512)
    require_success(native.worker(args))


def run_two_imagenet(model_dir, config, output):
    native = load_native(model_dir, "run_two_imagenet_top1_a100.py")
    native.bootstrap()
    import imagenet_native_a100 as imagenet

    dataset, protocol, records, labels, templates = native.preflight(imagenet, [config["model_id"]])
    native.run_model(imagenet, dataset, protocol, records[0], labels, templates)


def run_medsiglip(model_dir, config, output):
    bootstrap(model_dir)
    import numpy as np
    import torch

    native = load_native(model_dir, "medsiglip_native_a100.py")
    frozen = read_json(SETUP / "medsiglip_4090_frozen.json")
    selection = frozen["selection"]
    receipt = read_json(native.MODEL_ROOT / "download_receipt.json")
    if receipt["revision"] != native.MODEL_REVISION:
        raise ValueError("MedSigLIP checkpoint revision mismatch")
    native.inspect_h5("test")
    np.random.seed(native.SEED)
    torch.manual_seed(native.SEED)
    torch.cuda.manual_seed_all(native.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    adapter = native.MedSigLipAdapter()
    classifiers = native.prompt_classifiers(adapter)
    prompt = selection["selected_prompt"]
    targets, scores, elapsed = native.score_split(
        adapter, "test", selection["selected_preprocessing"],
        OrderedDict([(prompt, classifiers[prompt])]), 16,
    )
    np.savez(output / "predictions.npz", targets=targets, scores=scores[prompt])
    scorer = load_native(model_dir, "score_classification_top1.py")
    write_json(output / "classification_top1.json", scorer.score(output / "predictions.npz"))
    write_json(output / "metrics.json", {
        "status": "completed", "model_id": config["model_id"], "selection": selection,
        "num_samples": len(targets), "inference_seconds": elapsed,
        "test": native.auc_with_ci(targets, scores[prompt]), "strict_official_acceptance": False,
        "classification_result": "classification_top1.json",
    })


def run_streetclip(model_dir, config, output):
    bootstrap(model_dir)
    import torch
    import pyarrow.parquet as pq

    native = load_native(model_dir, "three_native_a100.py")
    native.b01.model_dir = lambda model_id: MODELS / model_id.replace("/", "__") / "weights"
    native.COUNTRY_PARQUET = raw_dataset('mmeb_country_1/test-00000-of-00001.parquet')
    native.COUNTRY_IMAGES = raw_dataset('mmeb_country_2')
    native.PREDICTION_ROOT = output
    if pq.ParquetFile(native.COUNTRY_PARQUET).metadata.num_rows != 1000:
        raise ValueError("Country211 diagnostic must contain 1,000 rows")
    if len(list(native.COUNTRY_IMAGES.iterdir())) != 1000:
        raise ValueError("Country211 diagnostic image count differs")
    torch.manual_seed(native.SEED)
    adapter = native.load_adapter(config["model_id"], "Transformers AutoModel/AutoProcessor")
    result = native.evaluate_country211(adapter, 16)
    write_json(output / "metrics.json", {
        "status": "completed", "model_id": config["model_id"], "result": result,
        "purpose": "A100 original engineering diagnostic baseline", "strict_official_acceptance": False,
    })


def run_bioclip(model_dir, config, output):
    bootstrap(model_dir)
    native = load_native(model_dir, "bioclip_native_a100.py")
    native.ROOT = ROOT
    spec = read_json(SETUP / "bioclip_spec_fixed.json")
    for model_id, model in spec["models"].items():
        model["local_dir"] = str(MODELS / model_id.replace("/", "__") / "weights")
    for dataset in spec["datasets"].values():
        dataset["path"] = str(raw_dataset(Path(dataset["path"]).name))
    native.SPEC_PATH = output / "spec.json"
    write_json(native.SPEC_PATH, spec)
    native.MANIFEST_PATH = SETUP / "original_metadata/bioclip_meta_album_eval_manifest.json"
    native.EVALUATOR_ROOT = SOURCES / "reference_code/bioclip-2"
    native.RESULT_ROOT = output
    sys.argv = ["bioclip", "--model", config["model_id"], "--workers", "0", "--run"]
    native.main()


def run_openclip(model_dir, config, output):
    bootstrap(model_dir)
    native = load_native(model_dir, "openclip_native_a100.py")
    model = native.MODELS[config["model_id"]]
    model["checkpoint"] = model_dir / "weights" / model["checkpoint"].name
    if "checkpoint_dir" in model:
        model["checkpoint_dir"] = model_dir / "weights"
    native.RESULT_DIR = output
    for suite in ("batch3", "batch4"):
        sys.argv = ["openclip", "--model-key", config["model_id"], "--suite", suite,
                    "--num-workers", "0"]
        require_success(native.main())


def run_special(model_dir, config, output):
    is_mme5 = config["model_id"].startswith("intfloat/")
    bootstrap(model_dir, "zeroshot-mme5" if is_mme5 else "zeroshot-main")
    if is_mme5:
        native = load_native(model_dir, "mme5_native_a100.py")
        native.OUT_DIR = output
        sys.argv = ["mme5"]
    else:
        native = load_native(model_dir, "fgclip_native_a100.py")
        spec = read_json(SETUP / "original_metadata/fgclip2_boxclass_cn_official_spec.json")
        spec["model"]["local_dir"] = str(model_dir / "weights")
        spec["dataset"]["local_root"] = str(raw_dataset('fgclip_box'))
        spec["dataset"]["manifest"] = str(SETUP / "original_metadata" / Path(spec["dataset"]["manifest"]).name)
        spec["evaluator"]["local_dir"] = str(SOURCES / "reference_code/FG-CLIP")
        native.SPEC_PATH = output / "spec.json"
        write_json(native.SPEC_PATH, spec)
        native.RESULT_ROOT = output
        os.environ["NATIVE_OUTPUT"] = str(output)
        sys.argv = ["fgclip", "--run"]
    native.main()


def run_colipri(model_dir, config, output):
    native = load_native(model_dir, "run_colipri_restored_a100.py")
    sys.argv = ["colipri"]
    native.main()
    scorer = load_native(model_dir, "score_colipri_binary.py")
    scorer.SOURCE = output / "native"
    scorer.main(output / "binary")


def run_restored(model_dir, config, output):
    base = load_native(model_dir, "run_restored_top1_a100.py")
    base.bootstrap()
    model_id = config["model_id"]
    base.result_file = lambda requested, filename: output / filename
    if model_id == base.CASHBOX_MODEL:
        files = read_json(model_dir / "inference/a100/cashbox_shards.json")
        if not base.run_cashbox(files):
            raise RuntimeError("Cashbox evaluation failed")
        return
    gmp, remaining = base.load_mvt_evaluators()
    if model_id == base.GMP_MODEL:
        gmp.MODEL_DIR = base.weight_dir(model_id)
        for paths in gmp.VARIANTS.values():
            for key in ("weight", "source_weight"):
                paths[key] = base.scoped(gmp.MODEL_DIR / paths[key].name)
        receipt = read_json(gmp.MODEL_DIR / "download_receipt.json")
        if receipt.get("revision") != config["revision"]:
            raise ValueError("CLIP-GmP checkpoint revision mismatch")
        mapping, records, labels, images = gmp.preflight(list(gmp.VARIANTS))
        for variant in gmp.VARIANTS:
            result = gmp.run_variant(variant, records, labels, images, 32)
            result.update(model_id=model_id, preflight=mapping, strict_official_acceptance=False,
                          classification_top1_percent=result["metrics"]["combined"]["unique_image_accuracy_percent"])
            write_json(output / f"{variant}.json", result)
    else:
        report, records, labels, images = remaining.preflight([model_id])
        mapping = report["model_to_dataset_to_reference"][0]
        result = remaining.run_model(model_id, mapping, records, labels, images, 32)
        result.update(model_id=model_id, strict_official_acceptance=False,
                      classification_top1_percent=result["metrics"]["combined"]["unique_image_accuracy_percent"])
        write_json(output / "summary.json", result)


RUNNERS = {
    "direct": run_direct,
    "chinese": run_chinese,
    "pe": run_pe,
    "rsicd": run_rsicd,
    "imagenet_remaining": run_imagenet_remaining,
    "two_imagenet": run_two_imagenet,
    "medsiglip": run_medsiglip,
    "streetclip": run_streetclip,
    "bioclip": run_bioclip,
    "openclip": run_openclip,
    "special": run_special,
    "colipri": run_colipri,
    "restored": run_restored,
}


def check_entry(model_dir, config):
    entry = config["native_entry"]
    errors = []
    if entry["runner"] not in RUNNERS:
        errors.append(f"Unknown native runner: {entry['runner']}")
    for value in entry["required_paths"]:
        path = model_dir / value
        if not path.exists():
            errors.append(f"Missing input or dependency: {path}")
    for script in (model_dir / "inference/a100").glob("*.py"):
        try:
            ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        except SyntaxError as error:
            errors.append(str(error))
    receipt_path = model_dir / "weights/download_receipt.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        revision = receipt.get("revision") or receipt.get("resolved_revision")
        if revision != config["revision"]:
            errors.append(f"Checkpoint receipt revision {revision} differs from {config['revision']}")
    evaluations = config["current_evaluation"]["evaluations"]
    if not evaluations:
        errors.append("Missing evaluation-to-result mapping")
    for evaluation in evaluations:
        if not (model_dir / evaluation["result_file"]).is_file():
            errors.append(f"Missing historical result: {evaluation['result_file']}")
    return {
        "model_id": config["model_id"], "checkpoint_revision": config["revision"],
        "evaluator": config["current_evaluation"]["evaluator"], "runner": entry["runner"],
        "evaluation_mapping": evaluations, "input_validation": "static_paths_and_python_syntax",
        "native_protocol_preflight": "performed_by_native_evaluator_at_execution",
        "full_gpu_rerun_verified_in_current_layout": False,
        "status": "entry_static_checks_passed" if not errors else "entry_static_checks_failed",
        "errors": errors,
    }


def inference_main(model_dir):
    model_dir = Path(model_dir).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", "--preflight-only", action="store_true",
                        help="Check entry wiring, file presence and Python syntax on CPU.")
    parser.add_argument("--output-root", type=Path,
                        help="Fresh result directory, relative to this model directory.")
    parser.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = read_json(model_dir / "model_config.json")
    mapping = check_entry(model_dir, config)
    print(json.dumps(mapping, ensure_ascii=False, indent=2), flush=True)
    if args.check_inputs or mapping["errors"]:
        return 2 if mapping["errors"] else 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (model_dir / (args.output_root or Path("result") / f"a100_{stamp}")).resolve()
    if not output.is_relative_to(model_dir / "result") or output == model_dir / "result":
        parser.error("--output-root must name a fresh subdirectory of this model's result directory")
    with (model_dir / "result/.inference.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "entry_mapping.json", mapping)
        write_json(output / "status.json", {"state": "running"})
        os.environ.update(
            ZERO_SHOT_OUTPUT_ROOT=str(output), A100_RUN_DIR=str(output),
            PYTHONPATH=str(CONTRIBUTOR) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python", PYTHONDONTWRITEBYTECODE="1",
        )
        os.chdir(ROOT)
        try:
            RUNNERS[config["native_entry"]["runner"]](model_dir, config, output)
        except SystemExit as error:
            write_json(output / "status.json", {"state": "failed" if error.code else "completed",
                                                 "exit_code": error.code})
            if error.code:
                raise
        except BaseException as error:
            write_json(output / "status.json", {"state": "failed", "error": repr(error)})
            raise
        else:
            write_json(output / "status.json", {"state": "completed", "exit_code": 0})
        write_json(model_dir / "result/latest_run.json", {"directory": str(output), "status": "completed"})
        print(f"Result directory: {output}", flush=True)
    return 0
