#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
ENOT_WORK="${ENOT_WORK:-/workspace/enot-visdrone-a100}"
mkdir -p "$ENOT_WORK"
ENOT_WORK="$(cd -- "$ENOT_WORK" && pwd -P)"
export BUCKET_ROOT ENOT_WORK

SLUG=enot-autodl-yolov8s-visdrone
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$ENOT_WORK/detection/ldx/models/$SLUG"
RUNNER="$SRC/sources/run_a100_original_val.sh"

exec 9>"$ENOT_WORK/.a100-run.lock"
flock -x 9
printf '%s  %s\n' '6f25930b9f772451b19436c503d24a2f389eb55924322a5db8fe27f408df5dd5' "$RUNNER" | sha256sum -c -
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
assert source.parent == local_results and source.name.startswith("a100_visdrone_val_")

record = json.loads((source / "run.json").read_text())
scores = json.loads((source / "standardized_detection/metrics.json").read_text())
info = json.loads((source / "model_info.json").read_text())
assert record["model"] == "ENOT-AutoDL/yolov8s_visdrone"
assert record["scope"] == "full" and record["device"] == "cuda:0"
assert record["dataset"] == "visdrone2019-det-val-enot"
timing = record["timing"]
assert len(record["completed_image_ids"]) == timing["actual_timed_images"] == scores["scope"]["completed_images"] == 548
assert timing["warmup_iterations"] == 20 and scores["scope"]["categories"] == 10
annotation_sha = "45471cfd2bf36ad549eaa75d96fec8ce0613a23fdade85bb9b6a5a942247fc8e"
assert record["annotations_sha256"] == scores["input_sha256"]["annotations.json"] == annotation_sha
assert info["device"] == record["device"] and info["dtype"] == "float32" and info["input_size"] == [928, 928]
assert info["inference_ultralytics_version"] == "8.0.199"
assert info["weight_sha256"] == "53910cdfafd0065503ffeafdd41a1acecf892551d0ab971cfc2cb869836a4558"
assert json.loads((source / "evaluation_summary.json").read_text())["state"] == "completed"
assert (source / "summary.txt").is_file()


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
