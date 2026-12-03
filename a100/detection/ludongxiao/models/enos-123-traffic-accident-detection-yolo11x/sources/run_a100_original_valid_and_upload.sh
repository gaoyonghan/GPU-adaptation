#!/usr/bin/env bash
set -euo pipefail

BUCKET_ROOT="${BUCKET_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)}"
TRAFFIC_A100_WORK="${TRAFFIC_A100_WORK:-/workspace/traffic-accident-a100}"
mkdir -p "$TRAFFIC_A100_WORK"
TRAFFIC_A100_WORK="$(cd -- "$TRAFFIC_A100_WORK" && pwd -P)"
export BUCKET_ROOT TRAFFIC_A100_WORK
SLUG=enos-123-traffic-accident-detection-yolo11x
SRC="$BUCKET_ROOT/detection/ludongxiao/models/$SLUG"
MODEL="$TRAFFIC_A100_WORK/detection/ldx/models/$SLUG"
RUNNER="$SRC/sources/run_a100_original_valid.sh"
printf '%s  %s\n' 'f7d52414d85bafc314d515eac1f4122ef303573d7bc556b546a81653dcd7a509' "$RUNNER" | sha256sum -c -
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
assert source.parent == local_results and source.name.startswith("a100_roboflow_v1_val_")
record = json.loads((source / "run.json").read_text())
scores = json.loads((source / "standardized_detection/metrics.json").read_text())
info = json.loads((source / "model_info.json").read_text())
assert record["model"] == "Enos-123/traffic-accident-detection-yolo11x"
assert record["scope"] == "full" and record["device"] == "cuda:0"
assert record["dataset"] == "roboflow-traffic-accident-detection-v1-val"
assert len(record["completed_image_ids"]) == scores["scope"]["completed_images"] == 295
assert record["annotations_sha256"] == "f3177b812b53a3405b1f1705424e4c79e567b3d8b6508e95280bfc230556fdfe"
assert record["timing"]["warmup_iterations"] == 20
assert info["device"] == record["device"] and info["dtype"] == "float32" and info["input_size"] == [512, 512]
assert info["inference_ultralytics_version"] == "8.4.21"
assert info["weight_sha256"] == "ea56e358905e79e1451170e699b21ad774ca95e12034ae1ab1f7d09fd3619cae"
assert json.loads((source / "evaluation_summary.json").read_text())["state"] == "completed"
target = results / source.name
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
