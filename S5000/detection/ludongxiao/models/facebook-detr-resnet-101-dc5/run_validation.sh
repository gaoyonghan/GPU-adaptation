#!/usr/bin/env bash
set -euo pipefail
model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export S5000_GPUS="${S5000_GPUS:-4 5}"
exec bash "$model/../_shared/detr_coco/run_validation.sh" "$model" "$@"
