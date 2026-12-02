#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [ "$#" -lt 1 ]; then
  echo "Usage: run.sh <model> [inference options]" >&2
  exit 2
fi
model_name="$1"
shift
case "$model_name" in
  *'/'*|*'..'*|'') echo "Invalid model name" >&2; exit 2 ;;
esac
source "$script_dir/activate.sh"
exec python -u "$script_dir/../models/$model_name/inference.py" "$@"
