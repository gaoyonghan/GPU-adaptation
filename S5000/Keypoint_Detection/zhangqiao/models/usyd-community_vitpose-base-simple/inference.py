#!/usr/bin/env python3
"""Run ViTPose inference on S5000 MUSA."""

import argparse
import fcntl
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
TASK = MODEL.parents[2]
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
    if not dataset.exists():
        dataset = shared / dataset.name.lower()

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--device", default="auto", help="auto or musa:N"
    )
    parser.add_argument(
        "--runtime", choices=("auto", "native"), default="auto"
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
    parser.add_argument("--batch-size", type=int, default=config["default_batch_size"])
    parser.add_argument(
        "--max-images", "--max-pairs", "--limit", dest="limit", type=int, default=0
    )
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
    args = parser.parse_args()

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


def select_card(parser, args):
    device = "musa:0" if args.device == "auto" else args.device
    match = re.fullmatch(r"musa(?::([0-9]+))?", device)
    if not match:
        parser.error("--device must be auto or musa:N")
    index = match.group(1)
    card = int(index or 0)
    if args.card is not None:
        if args.device != "auto" and index is not None and card != args.card:
            parser.error("--device and --card disagree")
        card = args.card
    return card


def build_command(args, card, output):
    command = [
        sys.executable,
        "-B",
        str(PIPELINE),
        "--model-dir",
        str(args.weights),
        "--dataset",
        str(args.dataset),
        "--output",
        str(output),
        "--batch-size",
        str(args.batch_size),
        "--limit",
        str(args.limit),
        "--device",
        f"musa:{card}",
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


def finish_run(output, target, task):
    json.loads((output / "protocol.json").read_text())
    manifest = json.loads((output / "inference_output.json").read_text())
    if manifest.get("state") != "completed" or manifest.get("task") != task:
        raise RuntimeError("Incomplete output manifest")
    summary = output / "evaluation_summary.json"
    if not summary.exists():
        return

    data = json.loads(summary.read_text())
    for item, relative in zip(data["results"], manifest["bundles"], strict=True):
        if not (output / relative).resolve().is_relative_to(output):
            raise RuntimeError("Bundle outside run")
        item["bundle"] = str(target / relative)
    write_json(summary, data)


def run_inference(command, env, output, target, description, config):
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
        finish_run(output, target, config["task"])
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
    card = select_card(parser, args)
    target = args.output_root
    description = {
        "output_root": str(target),
        "device": f"musa:{card}",
        "runtime": "native",
        "phase": args.phase,
    }
    if args.show_command:
        command = build_command(args, card, target)
        print(json.dumps(dict(description, command=command), indent=2))
        return 0

    env = {**os.environ, **RUN_ENV}
    with (MODEL / ".inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another inference is running for this model")
        if args.prepare_only:
            command = build_command(args, card, target)
            return subprocess.call(command, env=env)
        with tempfile.TemporaryDirectory(prefix=".inference-", dir=MODEL) as stage:
            output = Path(stage) / "run"
            command = build_command(args, card, output)
            run_inference(
                command, env, output, target, dict(description, command=command), config
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
