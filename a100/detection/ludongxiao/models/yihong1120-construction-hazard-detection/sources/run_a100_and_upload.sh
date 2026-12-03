#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
HAZARD_WORK="${HAZARD_WORK:-/workspace/construction-hazard-a100}"
mkdir -p "$HAZARD_WORK"
HAZARD_WORK="$(cd -- "$HAZARD_WORK" && pwd -P)"
export BUCKET_ROOT HAZARD_WORK

SLUG=yihong1120-construction-hazard-detection
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$HAZARD_WORK/detection/ldx/models/$SLUG"
RUNNER="$SRC/sources/run_a100_offline.sh"

exec 9>"$HAZARD_WORK/.a100-run.lock"
flock -x 9
printf '%s  %s\n' 'bd7ebeaf5a9131f77f5f392fce5207afa002df02ba09c8d520f08b9474af8c7d' "$RUNNER" | sha256sum -c -
bash "$RUNNER"

unset PYTHONPATH PYTHONHOME
python3 - "$MODEL" "$SRC/result" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

model, results = map(Path, sys.argv[1:])
local_results = (model / "result").resolve(strict=True)
source = Path((local_results / "latest_a100_run.txt").read_text().strip()).resolve(strict=True)
assert source.parent == local_results and source.name.startswith("a100_coco2017_val_")

record = json.loads((source / "run.json").read_text())
scores = json.loads((source / "standardized_detection/metrics.json").read_text())
info = json.loads((source / "model_info.json").read_text())
assert record["model"] == "yihong1120/Construction-Hazard-Detection"
assert record["scope"] == "full" and record["device"] == "cuda:0" and record["dataset"] == "coco2017_val"
timing = record["timing"]
assert len(record["completed_image_ids"]) == timing["actual_timed_images"] == scores["scope"]["completed_images"] == 5000
assert timing["warmup_iterations"] == 20 and scores["scope"]["categories"] == len(record["categories"]) == 1
assert record["annotations_sha256"] == "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
assert scores["input_sha256"]["annotations.json"] == "0054512322be46a8f4ddaae778bb01356145186d2783df9666d5dff0d38af8cf"
assert scores["input_sha256"]["predictions.json"] == record["predictions_sha256"]
assert info["device"] == record["device"] and info["dtype"] == "float32" and info["input_size"] == [640, 640]
assert info["weight_sha256"] == "e3d8ee5ca7ff00bbb888ee28f997952fa371a9f2904702c678e0a809fb43ce2c"
environment = json.loads((source / "a100_environment.json").read_text())
assert "A100" in environment["gpu"] and info["inference_ultralytics_version"] == environment["ultralytics"] == "8.4.113"
assert info["end2end"] and not info["nms"] and info["max_detections"] == 300
assert json.loads((source / "delivery_audit.json").read_text())["status"] == "passed"
assert json.loads((source / "evaluation_summary.json").read_text())["state"] == "completed"
assert (source / "summary.txt").read_text().startswith(record["model"] + " | ")


def fingerprint(path):
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
            size += len(block)
    return {"bytes": size, "sha256": sha.hexdigest()}


target = results / source.name
target.mkdir(parents=True)
files = {}
for original in sorted(path for path in source.rglob("*") if path.is_file()):
    relative = original.relative_to(source)
    output = target / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = fingerprint(original)
    for attempt in range(3):
        try:
            with original.open("rb") as reader, output.open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
            if fingerprint(output) != expected:
                raise OSError(f"Bucket readback differs: {output}")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    files[relative.as_posix()] = expected

marker = target / "upload_complete.json"
contents = json.dumps({"status": "completed", "files": files}, indent=2) + "\n"
marker.write_text(contents, encoding="utf-8")
assert marker.read_text(encoding="utf-8") == contents
(local_results / "latest_a100_bucket_run.txt").write_text(str(target) + "\n")
print(f"Saved and verified {len(files)} result files in {target}", flush=True)
PY
