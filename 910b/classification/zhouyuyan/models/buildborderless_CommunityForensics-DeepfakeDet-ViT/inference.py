"""Run the transferred model's preparation, inference and scoring on Ascend 910B."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

MODEL = Path(__file__).resolve().parent
TASK = MODEL.parents[2]
CONFIG = json.loads((MODEL / "inference/model_config.json").read_text())
REF = json.loads((MODEL / "npu_reference.json").read_text())
EVALUATOR_SHA = "3e4b17e041feb839793069c83db7256b738b3931d10a6d049932d41dbafe57d5"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=TASK.parent / "dataset" / REF["dataset"])
    p.add_argument("--device", default="npu:0")
    p.add_argument("--batch-size", type=int, default=REF["batch_size"])
    p.add_argument("--workers", type=int, default=REF["workers"])
    p.add_argument("--warmup", type=int, default=REF["warmup"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--run-name", default="run_910b_001" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    if a.run_name in ("", ".", "..") or Path(a.run_name).name != a.run_name:
        p.error("Use a single directory name for --run-name")
    if (a.batch_size, a.workers, a.warmup) != (REF["batch_size"], REF["workers"], REF["warmup"]):
        p.error("Run this comparison with the recorded NPU batch size, workers and warmup")
    if not 0 <= a.limit <= REF["images"]:
        p.error("Invalid image limit")
    for relative in CONFIG["dataset_required"]:
        if not (a.dataset / relative).exists():
            p.error(f"Missing dataset input: {a.dataset / relative}")
    manifest_sha = REF["samples_sha256"]
    if manifest_sha and sha256(a.dataset / "meta/samples.json") != manifest_sha:
        p.error("Dataset manifest differs from the selected NPU run")
    for relative, expected in REF["weight_sha256"].items():
        if sha256(MODEL / "weights" / relative) != expected:
            p.error(f"Weight differs from the recorded source: {relative}")
    if sha256(TASK / "evaluate.py") != EVALUATOR_SHA:
        p.error("Shared evaluator differs from the original NPU evaluator")
    if a.verify_only:
        print(f"Inputs verified: {REF['model']}")
        return
    sys.path.insert(0, str(MODEL.parents[1] / "environment"))
    sys.path.insert(0, str(MODEL / "inference"))
    from device_runtime import check_npu, directory_lock
    environment = check_npu(a.device)
    results = MODEL / "result"
    results.mkdir(exist_ok=True)
    target = results / a.run_name
    pending = results / ("." + a.run_name + ".staging")
    with directory_lock(results):
        if target.exists():
            p.error(f"Result already exists: {target}")
        pending.mkdir(exist_ok=False)
        output = pending / "output"
        command = [sys.executable, "-B", str(MODEL / "inference/run_pipeline.py"),
                   "--dataset", str(a.dataset.resolve()), "--device", a.device,
                   "--output", str(output), "--batch-size", str(a.batch_size),
                   "--workers", str(a.workers), "--warmup", str(a.warmup), "--limit", str(a.limit)]
        if a.evaluate:
            command.append("--evaluate")
        settings = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
        state = dict(model=REF["model"], state="running", reference_run=REF["npu_run"], device=a.device,
                     command=command, environment=environment, started_at=datetime.now().astimezone().isoformat())
        print("Output:", target, flush=True)
        try:
            with (pending / "inference.log").open("w") as log:
                worker = subprocess.Popen(command, env=settings, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, errors="replace")
                try:
                    for line in worker.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    if worker.wait():
                        raise RuntimeError(f"Inference or scoring failed: exit {worker.returncode}")
                except BaseException:
                    if worker.poll() is None:
                        worker.terminate()
                        worker.wait()
                    raise
            manifest = json.loads((output / "inference_output.json").read_text())
            timing = json.loads((output / "forward_timing.json").read_text())
            if manifest["state"] != "completed" or timing["images"] != (a.limit or REF["images"]):
                raise RuntimeError("Incomplete evaluation scope")
            sys.path.insert(0, str(TASK))
            from evaluate import load_bundle
            for bundle in manifest["bundles"]:
                load_bundle(output / bundle)
            if a.evaluate and not a.limit:
                for bundle in manifest["bundles"]:
                    scored = json.loads((output / bundle / "metrics.json").read_text())["scope"]["images"]
                    if scored != REF["scored_images"]:
                        raise RuntimeError(f"Scored images differ from NPU: {scored}")
            summary = output / "evaluation_summary.json"
            if summary.exists():
                value = json.loads(summary.read_text())
                for item in value.get("results", []):
                    bundle = Path(item["bundle"])
                    item["bundle"] = str(target / bundle.relative_to(output))
                summary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            (pending / "inference.log").replace(output / "inference.log")
            state.update(state="completed", return_code=0, finished_at=datetime.now().astimezone().isoformat())
            (output / "status.json").write_text(json.dumps(state, indent=2) + "\n")
            output.rename(target)
            pending.rmdir()
        except BaseException as error:
            state.update(state="failed", error=str(error), finished_at=datetime.now().astimezone().isoformat())
            (pending / "status.json").write_text(json.dumps(state, indent=2) + "\n")
            print("Failure records:", pending, file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
