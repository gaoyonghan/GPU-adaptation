#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
VISDRONE_WORK="${VISDRONE_WORK:-/workspace/visdrone-a100-original}"
mkdir -p "$VISDRONE_WORK"
VISDRONE_WORK="$(cd -- "$VISDRONE_WORK" && pwd -P)"
export BUCKET_ROOT VISDRONE_WORK
SRC="$BUCKET_ROOT/detection/ludongxiao/models/dronefreak-visdrone-yolov8s"
MODEL="$VISDRONE_WORK/detection/ldx/models/dronefreak-visdrone-yolov8s"
RUNNER="$SRC/sources/run_a100_original_val.sh"
printf '%s  %s\n' 'e99c43b7396e2f17e274bfc9765e990c59765657b6e85343f5ccfebb0f81ad91' "$RUNNER" | sha256sum -c -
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
state = json.loads((local_results / "latest_a100_original_run.json").read_text())
assert state["state"] == "completed" and len(state["runs"]) == 1
source = Path(state["runs"][0]["run_dir"]).resolve(strict=True)
assert source.parent.parent == local_results and source.name == "visdrone2019-det-val-dronefreak_val"
record = json.loads((source / "run.json").read_text())
scores = json.loads((source / "standardized_detection/metrics.json").read_text())
report = json.loads((source / "a100_environment.json").read_text())
assert record["model"] == "dronefreak/visdrone-yolov8s" and record["dataset"] == source.name
assert record["scope"] == "full" and record["device"] == "cuda:0" and "A100" in report["gpu"]
assert len(record["completed_image_ids"]) == scores["scope"]["completed_images"] == 548
assert record["annotations_sha256"] == "9810dd2563f2abf4ed14cc3460e2ef641d8a93537c383719d649a69e5d9a534b"
assert record["source_manifest_sha256"] == "75cb37da1c8b652a528d981e911579f3720d3f720f30538c77a448d856099ad7"
assert report["input_size"] == [1280, 1280] and report["tf32"] is False
stamp = source.parent.name.removeprefix("a100_original_visdrone_")
assert stamp != source.parent.name and stamp
target = results / f"a100_visdrone_original_val_{stamp}"
target.mkdir(parents=True)
(target / "local_run_path.txt").write_text(str(source) + "\n")


def fingerprint(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return {"bytes": path.stat().st_size, "sha256": sha.hexdigest()}

files = {}
for original in sorted(source.rglob("*")):
    if not original.is_file():
        continue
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
assert "summary.txt" in files and "standardized_detection/metrics.json" in files
marker = target / "upload_complete.json"
contents = json.dumps({"status": "completed", "files": files}, indent=2) + "\n"
marker.write_text(contents, encoding="utf-8")
assert marker.read_text(encoding="utf-8") == contents
(local_results / "latest_a100_bucket_run.txt").write_text(str(target) + "\n")
print(f"Saved and verified {len(files)} result files in {target}", flush=True)
PY
