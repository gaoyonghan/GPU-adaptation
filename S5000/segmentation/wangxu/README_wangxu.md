# 王旭的 S5000 图像分割

在已安装 MUSA 5.2 兼容驱动、Docker 和 `mthreads` 容器运行时的 Linux x86-64 宿主机执行。准备项目树、模型的 `weights/` 和对应的 `dataset/`。先阅读[目标模型 README](wangxu/models/)，确认其数据集和划分；正式复测复用模型记录的精度、样本范围和预处理。

## 1. 选择模型并导入镜像

| 模型目录 | 镜像标签 | 镜像压缩包 |
| --- | --- | --- |
| `Roboflow__rf-detr-segmentation` | `wangxu-segmentation-rfdetr-s5000:1.0` | [`s5000-wangxu-segmentation-rfdetr-1.0.tar.gz`](wangxu/environment/s5000-wangxu-segmentation-rfdetr-1.0.tar.gz) |
| `ibm-granite__granite-geospatial-uki-flooddetection` | `wangxu-segmentation-geo-s5000:1.0` | [`s5000-wangxu-segmentation-geo-1.0.tar.gz`](wangxu/environment/s5000-wangxu-segmentation-geo-1.0.tar.gz) |
| `wangxu/models/` 下其余 43 个模型 | `wangxu-segmentation-base-s5000:1.0` | [`s5000-wangxu-segmentation-base-1.0.tar.gz`](wangxu/environment/s5000-wangxu-segmentation-base-1.0.tar.gz) |

模型与原环境的对应记录见 [model_environment.csv](wangxu/environment/model_environment.csv)。基础和 RF-DETR 镜像使用 Python 3.10.22，RF-DETR 镜像包含其专用 Transformers 版本。Granite 镜像使用 Python 3.12.16，包含 TerraTorch、TorchGeo 和地理影像依赖。迁移时，将所用镜像压缩包及其同名 `.sha256` 文件一并复制。

下面以 CLIPSeg 为例。在同一个 Bash 终端依次执行。更换模型或宿主机 GPU 后，重新执行本节。`GPU` 填 `mthreads-gmi` 显示的空闲物理卡号，容器内该卡为 `musa:0`。

```bash
cd '/mnt/data/model inference for GPU adaptation' || exit 1
PROJECT=$(pwd -P)
MODEL_NAME='CIDAS__clipseg-rd64-refined'
GPU=6
MODEL="segmentation/wangxu/models/$MODEL_NAME"
IMAGE_DIR="$PROJECT/segmentation/wangxu/environment"

case "$MODEL_NAME" in
  Roboflow__rf-detr-segmentation) PROFILE=rfdetr ;;
  ibm-granite__granite-geospatial-uki-flooddetection) PROFILE=geo ;;
  *) PROFILE=base ;;
esac
IMAGE="wangxu-segmentation-$PROFILE-s5000:1.0"
ARCHIVE="s5000-wangxu-segmentation-$PROFILE-1.0.tar.gz"

DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo docker)
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$IMAGE_DIR" && sha256sum -c "$ARCHIVE.sha256" &&
   "${DOCKER[@]}" image load -i "$ARCHIVE") || exit 1
fi

test -f "$PROJECT/$MODEL/inference.py" && test -d "$PROJECT/$MODEL/weights" || exit 1
mkdir -p "$PROJECT/$MODEL/result"
GROUPS_ARGS=()
for group_id in $(id -G); do GROUPS_ARGS+=(--group-add "$group_id"); done

wx() {
  "${DOCKER[@]}" run --rm --runtime=mthreads --network none --shm-size=8g \
    --user "$(id -u):$(id -g)" "${GROUPS_ARGS[@]}" \
    -e "MTHREADS_VISIBLE_DEVICES=$GPU" -e MTHREADS_DRIVER_CAPABILITIES=compute,utility \
    -e HOME=/tmp -e USER=s5000 -e LOGNAME=s5000 -e HF_HOME=/tmp/huggingface \
    -e XDG_CACHE_HOME=/tmp/.cache -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    --mount "type=bind,src=$PROJECT,dst=/workspace,readonly" \
    --mount "type=bind,src=$PROJECT/$MODEL/result,dst=/workspace/$MODEL/result" \
    --workdir /workspace --entrypoint /bin/bash "$IMAGE" -c 'exec "$@"' wx "$@"
}
```

## 2. 小样本推理

```bash
wx python -B -c 'import torch,torch_musa; assert torch.musa.is_available() and torch.musa.device_count() == 1; print(torch.musa.get_device_name(0))'
RUN="$MODEL/result/smoke_container_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
wx python -B "$MODEL/inference.py" --device musa:0 --limit 4 --result-dir "$RUN" --dry-run &&
  wx python -B "$MODEL/inference.py" --device musa:0 --limit 4 --result-dir "$RUN"
```

`--dry-run` 校验命令参数和输出目录。少量样本的分割得分只用于验证流程。需要测试指定数据集或划分时，按模型 README 加 `--dataset` 或 `--split`。

## 3. 全量推理与评分

```bash
RUN="$MODEL/result/full_container_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
wx python -B "$MODEL/inference.py" --device musa:0 --result-dir "$RUN"
```

默认入口执行推理、标准分割结果导出和公共评分，结果写入 `result/` 下的新运行目录。复核已有导出结果时，可单独执行下列命令，`RUN` 指向要评分的运行目录。

```bash
wx python -B segmentation/evaluate.py --run-dir "$RUN"
```

<details>
<summary>特殊模型与评测口径</summary>

| 模型 | 数据集与环境 |
| --- | --- |
| `Roboflow__rf-detr-segmentation` | RF-DETR 镜像，读取 `dataset/COCO/` 的 `val2017` 实例标注。 |
| `ibm-granite__granite-geospatial-uki-flooddetection` | Granite 镜像，读取 `dataset/UKI-Flood/` 的 `holdout` 划分。 |
| `CIDAS__clipseg-rd64-refined` | 基础镜像，读取 `dataset/PhraseCut/` 的 `val` 划分。 |
| 其余模型 | 基础镜像。数据集、划分、计时指标和平台适配见各模型 [README](wangxu/models/)。 |

复测 A100 归档时沿用已确认的模型样本清单。语义分割、实例分割和其他任务的适用指标见[分割任务总说明](README.md)及本次运行的评分报告。

</details>
