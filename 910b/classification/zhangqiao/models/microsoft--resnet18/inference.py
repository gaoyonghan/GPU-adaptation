#!/usr/bin/env python3
"""Run ResNet-18 inference on Ascend 910B NPU."""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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
    parser.add_argument("--device", default="npu:0", help="NPU device in the form npu:N")
    parser.add_argument("--dataset", type=Path, default=dataset)
    parser.add_argument("--weights", type=Path, default=MODEL / "weights")
    parser.add_argument(
        "--output-root",
        "--output",
        type=Path,
        default=None,
        help="Run directory inside this model's result/",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-images", "--limit", dest="limit", type=int, default=0)
    parser.add_argument("--phase", choices=("smoke", "full"))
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

    if args.compare_existing and args.prepare_only:
        parser.error("--compare-existing requires fresh inference with --evaluate")

    if (
        args.batch_size <= 0
        or args.limit < 0

    ):
        parser.error("Invalid batch size, image limit or card index")
    if args.phase == "full" and args.limit:
        parser.error("--phase full requires --max-images 0")
    if args.phase == "smoke" and not args.limit:
        args.limit = 10
    args.phase = "smoke" if args.limit else "full"
    args.weights = args.weights.resolve()
    args.dataset = args.dataset.resolve()
    if args.output_root is None:
        args.output_root = MODEL / "result" / ("run_smoke" if args.phase == "smoke" else "run_910b_001")
    else:
        args.output_root = (MODEL / args.output_root).resolve()
    result = RESULT.resolve()
    if args.output_root.exists():
        parser.error(f"Output run already exists: {args.output_root}")
    if result not in args.output_root.parents:
        parser.error(
            "--output-root must be a new run directory inside this model's result/"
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


def select_device(parser, args):
    match = re.fullmatch(r"npu:([0-9]+)", args.device)
    if not match:
        parser.error("--device must use npu:N")
    index = int(match.group(1))
    probe = subprocess.run(
        [sys.executable, "-c", "import torch, torch_npu; print(int(torch.npu.is_available()))"],
        capture_output=True, text=True,
    )
    if probe.returncode or probe.stdout.strip() != "1":
        parser.error("The selected Python environment cannot access torch_npu")
    return "npu", index, True


def build_command(args, kind, card, native, output):
    command = [
        sys.executable, "-B", str(PIPELINE),
        "--model-dir", str(args.weights), "--dataset", str(args.dataset),
        "--output", str(output), "--batch-size", str(args.batch_size),
        "--limit", str(args.limit), "--device", f"npu:{card}",
    ]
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
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite run directory: {target}")
    output.rename(target)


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
            raise RuntimeError(f"Inference process exited with code {code}")
        subprocess.run([sys.executable, str(TASK / "evaluate.py"), "--run-dir", str(output)], env=env, check=True)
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
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "status.json", state)
        if log.exists():
            shutil.copy2(log, output / "inference.log")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            output.rename(target)
        raise


def main():
    config = json.loads((MODEL / "inference/model_config.json").read_text())
    parser, args = parse_args(config)
    kind, card, native = select_device(parser, args)
    target = args.output_root
    description = {
        "output_root": str(target),
        "device": f"npu:{card}",
        "runtime": "native",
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
