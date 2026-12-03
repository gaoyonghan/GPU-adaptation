#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
FOOTBALL_WORK="${FOOTBALL_WORK:-/workspace/football-a100-original}"
mkdir -p "$FOOTBALL_WORK"
FOOTBALL_WORK="$(cd -- "$FOOTBALL_WORK" && pwd -P)"
export BUCKET_ROOT FOOTBALL_WORK

SLUG=uisikdag-football-players-detection
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$FOOTBALL_WORK/detection/ldx/models/$SLUG"
RUNNER="$SRC/sources/run_a100_original_valid_reuse.sh"

exec 9>"$FOOTBALL_WORK/.a100-run.lock"
flock -x 9
printf '%s  %s\n' 'f7a269dc211f5162e392b7ab22f53106f02128085fd84e7a9aaf4d7bffc993c0' "$RUNNER" | sha256sum -c -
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
assert source.parent.parent == local_results and source.parent.name.startswith("a100_original_football_")
assert source.name == "roboflow-football-players-detection-v1_valid"
assert json.loads((source.parent / "pipeline_status.json").read_text())["state"] == "completed"

record = json.loads((source / "run.json").read_text())
scores = json.loads((source / "standardized_detection/metrics.json").read_text())
info = json.loads((source / "model_info.json").read_text())
assert record["model"] == "uisikdag/yolo-v8-football-players-detection"
assert record["scope"] == "full" and record["device"] == "cuda:0"
assert record["dataset"] == "roboflow-football-players-detection-v1_valid"
timing = record["timing"]
assert len(record["completed_image_ids"]) == timing["actual_timed_images"] == scores["scope"]["completed_images"] == 38
assert timing["warmup_iterations"] == 20 and scores["scope"]["categories"] == 4
assert record["categories"] == [
    {"id": i, "name": name} for i, name in enumerate(("ball", "goalkeeper", "player", "referee"), 1)
]
assert record["source_manifest_sha256"] == "49219b735848c11a4816e2d1d2dd0cf3cabb93b4a51024684d348e0fbc8856b1"
annotation_sha = "d3c17744b5643a09b3a5961ca7aa38960d734197e250c36cb639fe9a5b48c1d6"
assert record["annotations_sha256"] == scores["input_sha256"]["annotations.json"] == annotation_sha
assert scores["input_sha256"]["predictions.json"] == record["predictions_sha256"]
assert info["device"] == record["device"] and info["dtype"] == "float32" and info["input_size"] == [800, 800]
assert info["inference_ultralytics_version"] == "8.0.25"
assert info["weight_sha256"] == "844e9ad1ebafbd0c07f066e45aa87d9b87595dd9092dfee9cac3b10a6a5fa730"
assert json.loads((source / "evaluation_summary.json").read_text())["state"] == "completed"
validation = json.loads((source / "runtime_validation.json").read_text())
assert validation["status"] == "passed" and len(validation["cases"]) == 3
assert (source / "summary.txt").is_file()


def fingerprint(path):
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
            size += len(block)
    return {"bytes": size, "sha256": sha.hexdigest()}


target = results / source.parent.name / source.name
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
