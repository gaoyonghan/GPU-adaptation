#!/usr/bin/env python3
"""Run image classification on CUDA or Cambricon MLU."""

import argparse
import fcntl
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from time import perf_counter

MODEL = Path(__file__).resolve().parent
TASK = next(parent for parent in MODEL.parents if (parent / "evaluate.py").is_file())
OWNER = MODEL.parent.parent if MODEL.parent.name == "models" else MODEL.parent
PIPELINE = MODEL / "inference/run_pipeline.py"
RESULT = MODEL / "result"
RUN_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
}


def parse_args(config):
    shared = TASK.parent / "dataset"
    if not shared.exists():
        shared = TASK.parent / "Datasets"
    dataset = shared / config["dataset_name"]

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="auto", help="auto, cuda:N or mlu:N")
    parser.add_argument(
        "--runtime", choices=("auto", "native", "docker"), default="auto"
    )
    parser.add_argument(
        "--image", help="Override the Docker image for the selected device"
    )
    parser.add_argument("--dataset", type=Path, default=dataset)
    parser.add_argument("--weights", type=Path, default=MODEL / "weights")
    parser.add_argument(
        "--output-root",
        "--output",
        type=Path,
        default=Path("result/run_001"),
        help="Run directory inside this model's result/",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-images", "--limit", dest="limit", type=int, default=0)
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--card", type=int, help="Physical card index")
    parser.add_argument(
        "--evaluate", action="store_true", help="Run the standalone scorer"
    )
    parser.add_argument("--show-command", action="store_true", help="Print the command")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate existing inference outputs",
    )
    if (MODEL / "inference/compare_results.py").is_file():
        parser.add_argument("--compare-existing", action="store_true")
    parser.set_defaults(compare_existing=False)
    args = parser.parse_args()

    if args.compare_existing and (not args.evaluate or args.prepare_only):
        parser.error("--compare-existing requires fresh inference with --evaluate")

    if (
        args.batch_size <= 0
        or args.limit < 0
        or (args.card is not None and args.card < 0)
    ):
        parser.error("Invalid batch size, image limit or card index")
    if args.phase == "full" and args.limit:
        parser.error("--phase full requires --max-images 0")
    if args.phase == "smoke" and not args.limit:
        args.limit = 10
    args.phase = "smoke" if args.limit else "full"
    args.weights = args.weights.resolve()
    args.dataset = args.dataset.resolve()
    args.output_root = (MODEL / args.output_root).resolve()
    result = RESULT.resolve()
    if result not in args.output_root.parents:
        parser.error(
            "--output-root must be a run directory inside this model's result/"
        )
    if not (args.show_command or args.prepare_only):
        for root, key in (
            (args.weights, "required_weights"),
            (args.dataset, "dataset_required"),
        ):
            for name in config[key]:
                path = root / name
                exists = path.is_file() if key == "required_weights" else path.exists()
                if not exists:
                    parser.error(f"Missing input: {path}")
    return parser, args


def native_available(kind):
    if importlib.util.find_spec("torch") is None:
        return False
    if kind == "mlu" and importlib.util.find_spec("torch_mlu") is None:
        return False
    imports = "import torch, torch_mlu" if kind == "mlu" else "import torch"
    code = f"{imports}\nprint(int(torch.{kind}.is_available()))"
    probe = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return probe.returncode == 0 and probe.stdout.strip().endswith("1")


def select_device(parser, args):
    device = args.device
    if device == "auto":
        if Path("/dev/nvidia0").exists() or native_available("cuda"):
            device = "cuda:0"
        elif Path("/dev/cambricon_dev0").exists():
            device = "mlu:0"
        else:
            parser.error(
                "Cannot auto-detect hardware; specify --device cuda:0 or mlu:0"
            )
    match = re.fullmatch(r"(cuda|mlu)(?::([0-9]+))?", device)
    if not match:
        parser.error("--device must be auto, cuda:N, or mlu:N")
    kind, index = match.groups()
    card = int(index or 0)
    if args.card is not None:
        if args.device != "auto" and index is not None and card != args.card:
            parser.error("--device and --card disagree")
        card = args.card
    native = args.runtime == "native" or (
        args.runtime == "auto" and native_available(kind)
    )
    return kind, card, native


def docker_prefix(kind, card, args):
    runtime = OWNER / "environment/runtime.json"
    image = args.image or json.loads(runtime.read_text())["images"][kind]
    command = ["docker", "run", "--rm", "--network", "none", "--shm-size", "4g"]
    if kind == "cuda":
        command += ["--gpus", f"device={card}"]
    else:
        command += [
            "--device",
            f"/dev/cambricon_dev{card}:/dev/cambricon_dev0",
            "--device",
            "/dev/cambricon_ctl",
            "--device",
            f"/dev/cambricon_ipcm{card}:/dev/cambricon_ipcm0",
        ]
    for source, target in (
        (TASK, "/project"),
        (args.dataset, "/dataset"),
        (args.weights, "/weights"),
    ):
        mode = "" if target == "/project" else ",readonly"
        command += ["--mount", f"type=bind,source={source},target={target}{mode}"]
    command += ["--workdir", "/project"]
    for name, value in RUN_ENV.items():
        command += ["-e", f"{name}={value}"]
    return [*command, image, "python"]


def build_command(args, kind, card, native, output):
    prefix = [sys.executable]
    pipeline, dataset, weights = PIPELINE, args.dataset, args.weights
    if not native:
        prefix = docker_prefix(kind, card, args)
        project = Path("/project")
        pipeline = project / PIPELINE.relative_to(TASK)
        output = project / output.relative_to(TASK)
        dataset, weights = Path("/dataset"), Path("/weights")

    command = [
        *prefix,
        "-B",
        str(pipeline),
        "--model-dir",
        str(weights),
        "--dataset",
        str(dataset),
        "--output",
        str(output),
        "--batch-size",
        str(args.batch_size),
        "--limit",
        str(args.limit),
        "--device",
        f"{kind}:{card if native else 0}",
    ]
    if args.evaluate:
        command.append("--evaluate")
    if args.prepare_only:
        command.append("--prepare-only")
    return command


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def stream_output(command, env, log):
    with (
        log.open("w") as stream,
        subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process,
    ):
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
        except BaseException:
            process.terminate()
            raise
        return process.wait()


def publish_run(output, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        output.rename(target)
        return
    backup = target.with_name(f".{target.name}-previous-{uuid.uuid4().hex}")
    target.rename(backup)
    try:
        output.rename(target)
    except BaseException:
        backup.rename(target)
        raise
    shutil.rmtree(backup)


def finish_run(output, target, task, compare_existing):
    manifest = json.loads((output / "inference_output.json").read_text())
    if manifest.get("state") != "completed" or manifest.get("task") != task:
        raise RuntimeError("Incomplete output manifest")
    if compare_existing:
        sys.path[:0] = [str(MODEL / "inference"), str(TASK)]
        from compare_results import compare_results

        comparison = compare_results(target, output)
        write_json(output / "comparison.json", comparison)
        if not comparison["matched"]:
            write_json(RESULT / "last_comparison.json", comparison)
            raise RuntimeError("Results differ; previous run preserved")

    summary = output / "evaluation_summary.json"
    if not summary.exists():
        return

    data = json.loads(summary.read_text())
    for item, relative in zip(data["results"], manifest["bundles"], strict=True):
        if not (output / relative).resolve().is_relative_to(output):
            raise RuntimeError("Bundle outside run")
        item["bundle"] = str(target / relative)
    write_json(summary, data)


def run_inference(command, env, output, args, description, config):
    target = args.output_root
    started = perf_counter()
    log = output.parent / "inference.log"
    state = {
        **description,
        "task": config["task"],
        "model": config["model_id"],
        "started_at": datetime.now().astimezone().isoformat(),
    }
    code = 1
    try:
        print(f"Output: {target}", flush=True)
        code = stream_output(command, env, log)
        if code:
            raise RuntimeError(f"Inference/scoring process exited with code {code}")
        finish_run(output, target, config["task"], args.compare_existing)
        state.update(state="completed", status="completed", return_code=0)
        write_json(
            output / "status.json",
            dict(
                state,
                finished_at=datetime.now().astimezone().isoformat(),
                wall_seconds=perf_counter() - started,
            ),
        )
        shutil.copy2(log, output / "inference.log")
        publish_run(output, target)
    except Exception as exc:
        state.update(
            state="failed",
            status="failed",
            return_code=code or 1,
            reason=str(exc),
            finished_at=datetime.now().astimezone().isoformat(),
            wall_seconds=perf_counter() - started,
        )
        write_json(RESULT / "last_attempt.status.json", state)
        if log.exists():
            shutil.copy2(log, RESULT / "last_attempt.log")
        raise


def main():
    config = json.loads((MODEL / "inference/model_config.json").read_text())
    parser, args = parse_args(config)
    kind, card, native = select_device(parser, args)
    target = args.output_root
    description = {
        "output_root": str(target),
        "device": f"{kind}:{card}",
        "runtime": "native" if native else "docker",
        "phase": args.phase,
    }
    if args.show_command:
        command = build_command(args, kind, card, native, target)
        print(json.dumps(dict(description, command=command), indent=2))
        return 0

    env = {**os.environ, **RUN_ENV}
    with (MODEL / ".inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another inference is running for this model")
        if args.prepare_only:
            command = build_command(args, kind, card, native, target)
            return subprocess.call(command, env=env)
        with tempfile.TemporaryDirectory(prefix=".inference-", dir=MODEL) as stage:
            output = Path(stage) / "run"
            command = build_command(args, kind, card, native, output)
            run_inference(
                command, env, output, args, dict(description, command=command), config
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
