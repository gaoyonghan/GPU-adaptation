"""Run the checked-in S5000 detection entry points with their original evaluation protocols."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parents[1]
DETECTION = PROJECT / "detection"
MODELS = DETECTION / "ludongxiao/models"
COMMON = MODELS.parent / "inference_common"
SHARED = COMMON / "_shared"


def read(path):
    return json.loads(path.read_bytes())


def python(script, *args, env=None, cwd=PROJECT):
    subprocess.run([sys.executable, "-u", script, *map(str, args)], check=True, env=env, cwd=cwd)


def score(run):
    manifest = run / "inference_output.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Inference did not publish {manifest}")
    data = read(manifest)
    if data.get("scoring_ready") is False:
        print(f"推理完成，当前输入无可用评测协议。{data.get('reason', '')}", flush=True)
        return
    python(DETECTION / "evaluate.py", "--run-dir", run)


def configure(model, config):
    runtime = Path(os.environ["DETECTION_RUNTIME"])
    profiles = [runtime / item for item in config.get("profiles", [])]
    for profile in profiles:
        if not profile.is_dir():
            raise FileNotFoundError(f"Missing image profile: {profile}")
    paths = [model / item for item in config.get("source", [])] + profiles
    libraries = [str(model / item) for item in config.get("libraries", [])]
    if libraries:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([*libraries, os.environ["LD_LIBRARY_PATH"]])
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [*map(str, paths), os.environ.get("PYTHONPATH", "")]
    )
    if any(item.name in ("ultralytics-8.0.21", "ultralytics-8.0.23-cpuvision", "ultralytics-8.0.25-cpuvision")
           for item in profiles):
        config_dir = Path(os.environ["YOLO_CONFIG_DIR"])
        config_dir.mkdir(parents=True, exist_ok=True)
        settings = dict(datasets_dir=str(PROJECT / "dataset"), weights_dir=str(model / "weights"),
                        runs_dir=str(model / "result"), sync=False, uuid=0, settings_version="0.0.1")
        (config_dir / "settings.yaml").write_text(json.dumps(settings), encoding="utf-8")


def device_check():
    # Run the probe in its own process so it releases the device before the model starts.
    probe = """
import torch
import torch_musa

count = torch.musa.device_count()
if count != 1:
    raise RuntimeError(f"Expected one visible S5000 device, found {count}")
print(f"S5000 {torch.musa.get_device_name(0)} (musa:0)", flush=True)
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def direct(model, config, data, run, smoke):
    limit = ["--limit", config.get("smoke_images", 2)] if smoke else []
    if config.get("positional"):
        run.mkdir()
        args = [run]
    else:
        args = ["--output-dir", run]
    if config.get("dataset_arg"):
        args.extend(("--dataset", data))
    annotations = os.environ.get("DETECTION_ANNOTATIONS")
    if annotations:
        if not config.get("annotations_arg"):
            raise ValueError(f"{model.name} uses the annotations from its fixed evaluation protocol")
        args.extend(("--annotations", annotations))
    python(model / "inference.py", *args, *limit)
    score(run)
    if config.get("native_score"):
        python(model / config["native_score"], "--run-dir", run)
    if config.get("summary") and not smoke:
        python(model / "summarize.py", run)


def sharded(model, config, data, run, smoke):
    """Run one shard using the selected card, then use the original full-set aggregator."""
    protocol = config["entry"]
    entry = config.get("shared")
    root = SHARED / entry if entry else model
    runner = root / "inference.py"
    shard = run / "shard_0"
    run.mkdir()
    limit = ["--limit", config.get("smoke_images", 2)] if smoke else []
    if protocol == "shared":
        args = ["--model", model, "--output", shard]
        if entry == "rtdetr":
            args.extend(("--dataset", data))
        elif entry == "yolo_coco" and not (data / "ultralytics_val2017/val2017.txt").is_file():
            view = Path(os.environ["DETECTION_CACHE_ROOT"]) / "ultralytics_val2017"
            os.environ["DETECTION_YOLO_VIEW"] = str(view)
            python(root / "prepare_coco.py")
    elif protocol == "range":
        args = [data, shard] + (["--stop", config.get("smoke_images", 2)] if smoke else [])
        limit = []
    elif protocol == "sku":
        args = [shard]
    elif protocol == "paddle":
        python(model / "aggregate.py", "prepare", run, "--source", data / "OmniDocBench.json")
        args = ["--output", shard, "--images", data / "images", "--annotations",
                run / "standardized_detection/annotations.json"]
    else:
        args = ["--output", shard]
    python(runner, *args, *limit)

    if smoke and protocol != "sku":
        print(f"小样本前向完成。逐图输出位于 {shard}。", flush=True)
        return
    if protocol == "range":
        python(model / "score.py", data, run, shard)
        return
    if protocol == "sku":
        python(model / "aggregate.py", run, *limit)
        python(model / "score_challenge.py", run)
        score(run)
        python(model / "summarize.py", run)
        return
    if config.get("aggregate_positional"):
        python(root / "aggregate.py", run)
    else:
        aggregate = SHARED / config["aggregate"] if "aggregate" in config else root
        annotations = ["--annotations", data / config["ground_truth"]] if config.get("ground_truth") else []
        python(aggregate / "aggregate.py", "collect", run, *annotations)
    score(run)
    if not config.get("aggregate_positional"):
        python(aggregate / "aggregate.py", "summarize", run)


def positional_dataset(model, data, run, smoke):
    run.mkdir()
    if smoke:
        truth = read(data / "annotations.json")
        truth["images"] = truth["images"][:2]
        ids = {row["id"] for row in truth["images"]}
        truth["annotations"] = [row for row in truth["annotations"] if row["image_id"] in ids]
        with TemporaryDirectory(prefix="smoke-inputs-", dir=os.environ["DETECTION_CACHE_ROOT"]) as tmp:
            data_view = Path(tmp)
            (data_view / "images").symlink_to(data / "images", target_is_directory=True)
            (data_view / "annotations.json").write_text(json.dumps(truth), encoding="utf-8")
            python(model / "inference.py", data_view, run)
        return
    python(model / "inference.py", data, run)
    python(model / "score.py", data, run)


def locate(model, data, run, smoke):
    run.mkdir()
    shard = run / "shard_0"
    options = ["--stop", 2, "--first-query"] if smoke else []
    python(model / "inference.py", "--backend", "musa", "--batch", "--warmup", 1,
           "--dataset", data, "--output", shard, *options)
    if not smoke:
        python(model / "evaluate_grounding.py", run, shard / "queries.jsonl")


def tracking(model, run, smoke):
    run.mkdir()
    shard = run / "shard_0"
    python(model / "inference.py", "--output", shard, *(["--stop", 2] if smoke else []))
    if not smoke:
        python(model / "score_validation.py", run)


def wilddet(model, data, run, smoke):
    os.environ["PATH"] = str(model / ".runtime/bin") + os.pathsep + os.environ["PATH"]
    os.environ.update(
        SAM3_COMPILE="0", MIXED_PRECISION="32", BENCH_UNIFIED_SCORING="1", MAX_JOBS="2",
        TORCH_EXTENSIONS_DIR=os.environ["DETECTION_CACHE_ROOT"] + "/torch_extensions",
    )
    run.mkdir()
    shard = run / "shard_0"
    python(model / "prepare_data.py", data, shard, 0, 1, *(["--limit", 2] if smoke else []))
    os.environ.update(M27_RUN_DIR=str(shard), M27_MAX_IMAGES="0")
    python(model / "native/test_musa.py", cwd=shard / "workspace")
    if not smoke:
        python(model / "score.py", data, run)


def launch(model, config, run, mode):
    if run.exists():
        raise FileExistsError(run)
    data = PROJECT / "dataset" / config.get("dataset", "")
    entry = config["entry"]
    if entry != "bucket" and not data.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {data}")
    configure(model, config)
    smoke = mode == "smoke"
    if entry == "bucket":
        bucket_id = config["bucket_id"]
        native_lvis = not smoke and config.get("protocol", "").startswith("LVIS")
        python(COMMON / "bucket_run.py", model, run, 0, mode,
               "--dataset-root", "/mnt/afs/lijianxu/dataset",
               *(["--native-only"] if native_lvis else []))
        if native_lvis:
            paths = [str(Path(os.environ["DETECTION_RUNTIME"]) / "lvis-0.5.3"), os.environ["PYTHONPATH"]]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
            python(COMMON / "score_native_lvis.py", run, bucket_id, env=env)
    elif entry == "direct":
        direct(model, config, data, run, smoke)
    elif entry == "original":
        python(model / "inference_original.py", "--dataset-root", data, "--output-dir", run,
               *(["--limit", 2] if smoke else []))
    elif entry == "positional_dataset":
        positional_dataset(model, data, run, smoke)
    elif entry == "locate":
        locate(model, data, run, smoke)
    elif entry == "tracking":
        tracking(model, run, smoke)
    elif entry == "wilddet":
        wilddet(model, data, run, smoke)
    else:
        sharded(model, config, data, run, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch_parser = commands.add_parser("run")
    launch_parser.add_argument("model", type=Path)
    launch_parser.add_argument("run", type=Path)
    launch_parser.add_argument("mode", choices=("smoke", "full"))
    score_parser = commands.add_parser("score")
    score_parser.add_argument("run", type=Path)
    args = parser.parse_args()

    if args.command == "score":
        score(args.run)
    else:
        model = args.model.resolve()
        config_file = model / "inference/s5000.json"
        if model.parent != MODELS or not config_file.is_file():
            parser.error(f"Unknown S5000 detection model: {model}")
        for name in ("DETECTION_CACHE_ROOT", "YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
            Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
        device_check()
        launch(model, read(config_file), args.run, args.mode)


if __name__ == "__main__":
    main()
