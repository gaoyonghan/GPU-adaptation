#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
YOLOX_WORK="${YOLOX_WORK:-/workspace/qualcomm-yolox-a100}"
mkdir -p "$YOLOX_WORK"
YOLOX_WORK="$(cd -- "$YOLOX_WORK" && pwd -P)"
export BUCKET_ROOT YOLOX_WORK

SLUG=qualcomm-yolox
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$YOLOX_WORK/detection/ldx/models/$SLUG"
RUNNER="$SRC/sources/run_a100.sh"

exec 9>"$YOLOX_WORK/.a100-run.lock"
flock -x 9
printf '%s  %s\n' 'bbc12148d7b129cbeb26d2458b2f309d539b465a0827f103b0921e3570839ef4' "$RUNNER" | sha256sum -c -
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
assert record["model"] == "qualcomm/Yolo-X"
assert record["scope"] == "full" and record["device"] == "cuda:0" and record["dataset"] == "coco2017_val"
timing = record["timing"]
assert len(record["completed_image_ids"]) == timing["actual_timed_images"] == scores["scope"]["completed_images"] == 5000
assert timing["warmup_iterations"] == 20 and scores["scope"]["categories"] == len(record["categories"]) == 80
assert record["annotations_sha256"] == "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
assert scores["input_sha256"]["annotations.json"] == "c0c7d19840a737e4df77b5f0453761b1dc46e2a448337789480cc67c3df64a34"
assert scores["input_sha256"]["predictions.json"] == record["predictions_sha256"]
assert info["device"] == record["device"] and info["dtype"] == "float32" and info["image_size"] == [640, 640]
assert info["weight_sha256"] == "4b2ed609fe0149b98e13ac0540a45dd295ff27c2e875cd72737819e59a665a19"
assert info["external_data_sha256"] == "ad547cab56fc4945295bea8e583f463af6f7b395f2c7de44284effcff774f40c"
validation = json.loads((source / "runtime_validation.json").read_text())
assert validation["status"] == "passed" and "A100" in validation["device_name"] and len(validation["cases"]) == 3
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
