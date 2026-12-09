#!/usr/bin/env bash
set -euo pipefail

model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$model/../_shared/rtdetr/run_validation.sh" "$model" "$@"
