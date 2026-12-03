#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
DFINE_SMALL_WORK="${DFINE_SMALL_WORK:-/workspace/dfine-small-a100}"
mkdir -p "$DFINE_SMALL_WORK"
DFINE_SMALL_WORK="$(cd -- "$DFINE_SMALL_WORK" && pwd -P)"
export BUCKET_ROOT DFINE_SMALL_WORK

SLUG=ustc-community-dfine-small-coco
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$DFINE_SMALL_WORK/detection/ldx/models/$SLUG"
RUNNER="$SRC/sources/run_a100_offline.sh"

exec 9>"$DFINE_SMALL_WORK/.a100-run.lock"
flock -x 9
printf '%s  %s\n' '6a3a77e1042f82f3d15ce0fb2f2ad83e4fc187e78ad392de2107f460e439692d' "$RUNNER" | sha256sum -c -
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
assert record["model"] == "ustc-community/dfine-small-coco"
assert record["scope"] == "full" and record["device"] == "cuda:0" and record["dataset"] == "coco2017_val"
timing = record["timing"]
assert len(record["completed_image_ids"]) == timing["actual_timed_images"] == scores["scope"]["completed_images"] == 5000
assert timing["warmup_iterations"] == 20 and scores["scope"]["categories"] == len(record["categories"]) == 80
assert record["annotations_sha256"] == "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
assert scores["input_sha256"]["annotations.json"] == "c0c7d19840a737e4df77b5f0453761b1dc46e2a448337789480cc67c3df64a34"
assert scores["input_sha256"]["predictions.json"] == record["predictions_sha256"]
assert info["device"] == record["device"] and info["dtype"] == "float32" and info["image_size"] == {"height": 640, "width": 640}
assert info["weight_sha256"] == "a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f"
environment = json.loads((source / "a100_environment.json").read_text())
assert "A100" in environment["gpu"] and info["transformers_version"] == environment["transformers"] == "5.9.0"
assert info["attention_implementation"] == "eager" and info["queries"] == 300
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
