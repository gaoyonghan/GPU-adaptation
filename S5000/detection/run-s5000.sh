#!/usr/bin/env bash
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
models="$project/detection/ludongxiao/models"
default_image='s5000-detection-unified:1.0'
image=${S5000_DETECTION_IMAGE:-$default_image}

usage() {
    cat <<'USAGE'
用法
  bash detection/run-s5000.sh MODEL_DIR GPU smoke|full
  bash detection/run-s5000.sh --score RUN_DIR

MODEL_DIR 可以是模型目录名，也可以是项目内 detection/ludongxiao/models/ 下的完整路径。
GPU 使用 mthreads-gmi 显示的物理编号。数据集路径见 detection/README.md。
USAGE
}

if [[ ${1:-} == --help || ${1:-} == -h || $# == 0 ]]; then
    usage
    exit 0
fi

docker_cmd=(docker)
if ! docker info >/dev/null 2>&1; then
    docker_cmd=(sudo docker)
fi
if ! "${docker_cmd[@]}" image inspect "$image" >/dev/null; then
    printf '找不到镜像 %s。请先按 detection/README.md 导入镜像。\n' "$image" >&2
    exit 1
fi

mounts=(--mount "type=bind,source=$project,target=/workspace")
options=(--user "$(id -u):$(id -g)" --network none --shm-size=8g --workdir /workspace
    -e HOME=/tmp -e "USER=$(id -un)" -e "LOGNAME=$(id -un)"
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false
    -e YOLO_AUTOINSTALL=false -e YOLO_OFFLINE=true -e WANDB_MODE=disabled
    -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
    -e DETECTION_CACHE_ROOT=/tmp/detection-cache -e XDG_CACHE_HOME=/tmp/detection-cache
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/detection-cache/inductor -e TRITON_CACHE_DIR=/tmp/detection-cache/triton
    -e YOLO_CONFIG_DIR=/tmp/detection-cache/ultralytics -e MPLCONFIGDIR=/tmp/detection-cache/matplotlib)
runner=(python -u detection/run_s5000.py)
assets=$(realpath -e -- "${S5000_ASSET_ROOT:-$project}")
data_base="${S5000_DATASET_ROOT:-$assets/dataset}"
if [[ -d $data_base ]]; then
    data=$(realpath -e -- "$data_base")
    mkdir -p -- "$project/dataset"
    mounts+=(--mount "type=bind,source=$data,target=/workspace/dataset,readonly")
    # The archived COCO view uses these absolute links inside the container.
    for alias in '/mnt/data/model inference for GPU adaptation' '/home/ecs-user/model inference for GPU adaptation'; do
        mounts+=(--mount "type=bind,source=$data,target=$alias/dataset,readonly")
    done
fi
bucket_root=${S5000_BUCKET_ROOT:-/mnt/afs/lijianxu}
if [[ -d $bucket_root ]]; then
    mounts+=(--mount "type=bind,source=$(realpath -e -- "$bucket_root"),target=/mnt/afs/lijianxu,readonly")
fi

if [[ $1 == --score ]]; then
    if [[ $# != 2 || ! -d $2 ]]; then
        usage >&2
        exit 2
    fi
    result="$(realpath -e -- "$2")"
    if [[ ! -f "$result/inference_output.json" ]]; then
        printf '缺少推理清单 %s/inference_output.json。\n' "$result" >&2
        exit 2
    fi
    exec "${docker_cmd[@]}" run --rm "${options[@]}" "${mounts[@]}" \
        --mount "type=bind,source=$result,target=/score-run" "$image" "${runner[@]}" score /score-run
fi

if [[ $# != 3 || ! $2 =~ ^[0-9]+$ || ( $3 != smoke && $3 != full ) ]]; then
    usage >&2
    exit 2
fi
if [[ $1 == */* ]]; then
    model_path="$(realpath -e -- "$1")"
else
    model_path="$(realpath -e -- "$models/$1")"
fi
model=${model_path##*/}
if [[ ! -d $model_path || $model_path != "$models/$model" || $model == .* || $model == _* ]]; then
    printf '模型必须在 %s 下。\n' "$models" >&2
    exit 2
fi

gpu=$2
mode=$3
if [[ ! -d $data_base ]]; then
    printf '找不到数据集根目录 %s。\n' "$data_base" >&2
    exit 2
fi
asset_model="$assets/detection/ludongxiao/models/$model"
if [[ ! -d $asset_model && -d "$assets/detection/ldx/models/$model" ]]; then
    asset_model="$assets/detection/ldx/models/$model"
fi
if [[ ! -d $asset_model/weights ]]; then
    printf '找不到模型权重目录 %s/weights。\n' "$asset_model" >&2
    exit 2
fi

asset_paths=$(python3 -c '
import json
from pathlib import Path
import sys
print("\n".join(json.loads(Path(sys.argv[1]).read_bytes())["external_assets"]))
' "$model_path/inference/s5000.json")
while IFS= read -r relative; do
    asset="$asset_model/$relative"
    if [[ -d $asset ]]; then
        mkdir -p -- "$model_path/$relative"
        mounts+=(--mount "type=bind,source=$(realpath -e -- "$asset"),target=/workspace/detection/ludongxiao/models/$model/$relative,readonly")
    fi
done <<< "$asset_paths"
if [[ -n ${S5000_ANNOTATIONS:-} ]]; then
    annotations="$(realpath -e -- "$S5000_ANNOTATIONS")"
    [[ -f $annotations ]] || { printf '找不到标注文件 %s。\n' "$annotations" >&2; exit 2; }
    mounts+=(--mount "type=bind,source=$annotations,target=/evaluation-annotations.json,readonly")
    options+=(-e DETECTION_ANNOTATIONS=/evaluation-annotations.json)
fi

for group in video render; do
    gid="$(getent group "$group" | cut -d: -f3 || true)"
    [[ -z $gid ]] || options+=(--group-add "$gid")
done
options+=(--runtime=mthreads -e "MTHREADS_VISIBLE_DEVICES=$gpu"
    -e MTHREADS_DRIVER_CAPABILITIES=compute,utility -e MUSA_VISIBLE_DEVICES=0)

stamp="$(date -u +%Y%m%dT%H%M%S_%NZ)"
relative_run="detection/ludongxiao/models/$model/result/s5000_${mode}_$stamp"
mkdir -p -- "$model_path/result"
printf '结果目录：%s/%s\n' "$project" "$relative_run"

exec "${docker_cmd[@]}" run --rm "${options[@]}" "${mounts[@]}" "$image" \
    "${runner[@]}" run "/workspace/detection/ludongxiao/models/$model" "/workspace/$relative_run" "$mode"
