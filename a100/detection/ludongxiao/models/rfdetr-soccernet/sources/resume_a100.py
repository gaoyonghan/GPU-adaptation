#!/usr/bin/env python3
"""Resume the SoccerNet scorer and publication from completed A100 predictions."""

import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


IMAGE_COUNT = 36_750
PREDICTION_COUNT = IMAGE_COUNT * 300
PROTOCOL = (
    "model", "revision", "model_sha256", "dataset", "dataset_revision", "split",
    "annotation_sha256", "full_split", "actual_images", "total_split_images",
    "dtype", "batch_size", "tf32", "input_size", "warmup_excluded", "preprocessing",
    "postprocessing", "timing_formula", "timing_excludes", "prediction_count",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def score_existing_predictions(work, run):
    progress_file = run / "progress.json"
    progress = read_json(progress_file)
    if progress["stage"] not in {"coco_evaluation", "recovery_scoring"} or progress["processed"] != IMAGE_COUNT:
        raise ValueError("The run has no complete set of A100 predictions to score.")

    baseline = work / "baseline_s5000"
    reference = read_json(baseline / "metrics.json")
    image_bytes = (run / "input_manifest.json").read_bytes()
    if image_bytes != (baseline / "input_manifest.json").read_bytes():
        raise ValueError("The A100 image manifest differs from the S5000 reference.")
    images = json.loads(image_bytes)
    assert len(images) == IMAGE_COUNT
    with (run / "forward_timings.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(int(row["image_id"]), row["file_name"]) for row in rows] == [
        (image["image_id"], image["file_name"]) for image in images
    ]
    seconds = [float(row["forward_seconds"]) for row in rows]
    assert all(math.isfinite(value) and value > 0 for value in seconds)
    total = math.fsum(seconds)
    assert math.isclose(total, progress["forward_seconds"], rel_tol=1e-10)

    predictions = run / "predictions_coco.json"
    with predictions.open("rb") as stream:
        assert stream.readline() == b"[\n"
        count = sum(line.startswith(b"{") for line in stream)
        stream.seek(-3, os.SEEK_END)
        assert stream.read() == b"\n]\n"
    assert count == PREDICTION_COUNT

    annotation = work / "data/soccernet_test/annotations.json"
    assert fingerprint(annotation)["sha256"] == reference["annotation_sha256"]
    assert fingerprint(work / "model/model.safetensors")["sha256"] == reference["model_sha256"]

    sys.path.insert(0, str(work))
    import torch
    from eval_rfdetr import recompute_coco

    assert torch.cuda.is_available(), "Use the original A100 container and its CUDA environment."
    gpu = torch.cuda.get_device_name(0)
    assert "A100" in gpu, gpu
    progress["stage"] = "recovery_scoring"
    write_json(progress_file, progress)
    print(f"Resuming CPU COCO scoring from {count:,} predictions.", flush=True)
    started = time.monotonic()
    accuracy = recompute_coco(annotation, predictions, [image["image_id"] for image in images], run)
    for key in ("AP", "AP50", "AP75"):
        assert 0 <= accuracy[key] <= 1
    metrics = {key: reference[key] for key in PROTOCOL}
    metrics.update(
        device="cuda:0", device_name=gpu, torch_version=str(torch.__version__),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        forward_seconds_total=total, forward_ms_mean=total * 1000 / IMAGE_COUNT,
        accuracy=accuracy, completed_utc=datetime.now(timezone.utc).isoformat(),
        inference_wall_seconds=progress["wall_seconds"], recovery_scoring_seconds=time.monotonic() - started,
        source_sha256={name: fingerprint(work / name)["sha256"] for name in ("eval_rfdetr.py", "rfdetr_runtime.py")},
    )
    write_json(run / "metrics.json", metrics)
    progress.update(stage="complete", accuracy=accuracy, metrics="metrics.json")
    write_json(progress_file, progress)


def publish(run, target):
    target.mkdir(parents=True, exist_ok=True)
    files = {}
    for source in sorted(run.iterdir()):
        if not source.is_file() or source.suffix == ".partial":
            continue
        output = target / source.name
        expected = fingerprint(source)
        if not output.is_file() or fingerprint(output) != expected:
            print(f"Writing {source.name} ({expected['bytes']:,} bytes)", flush=True)
            for attempt in range(3):
                try:
                    with source.open("rb") as reader, output.open("wb") as writer:
                        shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
                    if fingerprint(output) != expected:
                        raise OSError(f"Bucket readback differs: {output}")
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        files[source.name] = expected
    marker = target / "upload_complete.json"
    completed = {"status": "completed", "files": files}
    marker.write_text(json.dumps(completed, indent=2) + "\n", encoding="utf-8")
    assert read_json(marker) == completed
    (run.parent / "latest_a100_bucket_run.txt").write_text(str(target) + "\n", encoding="utf-8")
    print(f"Saved and verified {len(files)} result files in {target}", flush=True)


def main():
    work = Path(os.environ.get("SOCCERNET_A100_WORK", "/workspace/rfdetr-soccernet-a100"))
    runs = sorted(path for path in (work / "results").glob("full_test_a100_*") if path.is_dir())
    if not runs:
        raise SystemExit(f"No local A100 run found in {work / 'results'}. Use the original container.")
    run = runs[-1]
    target = Path(__file__).resolve().parents[1] / "result" / run.name

    with (work / ".a100-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The original A100 job still holds the run lock. Leave it running.")
            progress = run / "progress.json"
            if progress.is_file():
                print(progress.read_text(encoding="utf-8"))
            status = subprocess.run(["ps", "-eo", "pid,stat,time,rss,args"], text=True, capture_output=True, check=True)
            for line in status.stdout.splitlines():
                if " eval_rfdetr.py " in line or " compare_results.py " in line:
                    print(line.strip())
            return
        if (target / "upload_complete.json").is_file():
            print(f"Already saved and verified: {target}")
            return
        if not (run / "metrics.json").is_file():
            score_existing_predictions(work, run)
        subprocess.run([sys.executable, str(work / "compare_results.py"), str(run)], check=True)
        metrics = read_json(run / "metrics.json")
        assert metrics["device"] == "cuda:0" and "A100" in metrics["device_name"]
        summary = (
            f"{metrics['model']} | {metrics['device_name']} | SoccerNet/SN-Tracking-2023 test\n"
            f"AP: {metrics['accuracy']['AP']:.6%}\nAP50: {metrics['accuracy']['AP50']:.6%}\n"
            f"Mean synchronized forward: {metrics['forward_ms_mean']:.6f} ms/image\n"
        )
        if not (run / "summary.txt").is_file():
            (run / "summary.txt").write_text(summary, encoding="utf-8")
        if not (run / "a100_requirements.txt").is_file():
            with (run / "a100_requirements.txt").open("w", encoding="utf-8") as stream:
                subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
        print(summary, end="", flush=True)
        publish(run, target)


if __name__ == "__main__":
    main()
