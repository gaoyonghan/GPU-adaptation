# 王旭的 S5000 图像分类

在已安装 MUSA 5.2 兼容驱动、Docker 和 `mthreads` 容器运行时的 Linux x86-64 宿主机执行。准备项目树、模型的 `weights/` 和对应的 `dataset/`，按[模型目录](wangxu/models/)内的 `README.md` 核对权重和数据集划分。镜像提供运行环境，容器从项目目录读取代码、数据及权重。

## 1. 选择模型并导入镜像

| 模型目录 | 镜像标签 | 镜像压缩包 |
| --- | --- | --- |
| `Anzhc--Race-Classification-FairFace-YOLOv8`、`aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier` | `wangxu-classification-yolo-h5-s5000:1.0` | [`s5000-wangxu-classification-yolo-h5-1.0.tar.gz`](wangxu/environment/s5000-wangxu-classification-yolo-h5-1.0.tar.gz) |
| `wangxu/models/` 下其余 178 个模型 | `zhangqiao-classification-s5000-unified:1.0` | [`s5000-classification-unified-1.0.tar.gz`](zhangqiao/environment/s5000-classification-unified-1.0.tar.gz) |

模型与原环境的一一对应记录见 [model_environment.csv](wangxu/environment/model_environment.csv)。两个镜像都使用 Python 3.10.22 和 MUSA 5.2。YOLO/H5 镜像包含项目需要的 Ultralytics、OpenCV、h5py 和 OpenCV 动态库。迁移时，将所用镜像压缩包及其同名 `.sha256` 文件一并复制。

下面以 Kaludi 食品分类模型为例。在同一个 Bash 终端依次执行。更换模型或宿主机 GPU 后，重新执行本节。`GPU` 填 `mthreads-gmi` 显示的空闲物理卡号，容器内该卡为 `musa:0`。

```bash
cd '/mnt/data/model inference for GPU adaptation' || exit 1
PROJECT=$(pwd -P)
MODEL_NAME='Kaludi_food-category-classification-v2.0'
GPU=6
MODEL="classification/wangxu/models/$MODEL_NAME"

case "$MODEL_NAME" in
  Anzhc--Race-Classification-FairFace-YOLOv8|aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier)
    IMAGE='wangxu-classification-yolo-h5-s5000:1.0'
    IMAGE_DIR="$PROJECT/classification/wangxu/environment"
    ARCHIVE='s5000-wangxu-classification-yolo-h5-1.0.tar.gz'
    ;;
  *)
    IMAGE='zhangqiao-classification-s5000-unified:1.0'
    IMAGE_DIR="$PROJECT/classification/zhangqiao/environment"
    ARCHIVE='s5000-classification-unified-1.0.tar.gz'
    ;;
esac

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
    -e XDG_CACHE_HOME=/tmp/.cache -e YOLO_CONFIG_DIR=/tmp/Ultralytics \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    --mount "type=bind,src=$PROJECT,dst=/workspace,readonly" \
    --mount "type=bind,src=$PROJECT/$MODEL/result,dst=/workspace/$MODEL/result" \
    --workdir /workspace --entrypoint /bin/bash "$IMAGE" -c 'exec "$@"' wx "$@"
}
```

## 2. 小样本推理

先确认容器识别到一张 S5000。Kaludi 和支持 `--smoke` 的模型可以使用下列命令。

```bash
wx python -B -c 'import torch,torch_musa; assert torch.musa.is_available() and torch.musa.device_count() == 1; print(torch.musa.get_device_name(0))'
RUN="$MODEL/result/smoke_container_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
wx python -B "$MODEL/inference.py" --device 0 --smoke --output-dir "$RUN" &&
  wx python -I -B classification/evaluate.py --run-dir "$RUN"
```

如模型 README 提供 `--limit`，按它的参数做小样本验证。入口未提供小样本参数时，可用 `wx python -B "$MODEL/inference.py" --help` 查看接口，再按下一节运行完整评测。

## 3. 全量推理与评分

```bash
RUN="$MODEL/result/full_container_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
wx python -B "$MODEL/inference.py" --device 0 --output-dir "$RUN" &&
  wx python -I -B classification/evaluate.py --run-dir "$RUN"
```

默认使用模型配置中固定的数据源、样本范围、精度、预热和批大小。如果模型 README 要求额外参数，将它们加到 `inference.py` 命令中，数据路径使用容器内的 `/workspace/dataset/`。若只需重新评分，给公共评分器传入已有运行目录。各次结果分开保存在模型的 `result/` 下，推理和评分成功后可在该目录查看 `evaluation_summary.json`、评分文件和前向计时摘要。

<details>
<summary>特殊模型与评分方式</summary>

| 模型 | 运行说明 |
| --- | --- |
| `fancyfeast_joytag`、`Camais03_camie-tagger`、`Camais03_camie-tagger-v2` | 用 `wx python -B "$MODEL/inference.py" --device 0 --output-dir "$RUN"`。推理入口自行完成项目内多标签评分，指标和产物位置见模型 README。 |
| `Grio43_OppaiOracle`、`animetimm_convnextv2_huge.dbv4-full` | 上面的全量命令可使用公共评分器生成多标签指标。数据集图片和固定标签清单均按各模型 README 准备。 |
| `Anzhc--Race-Classification-FairFace-YOLOv8` | 选择 YOLO/H5 镜像。默认逐个运行五套已归档权重，可按模型 README 使用 `--variant` 选择其中一套。 |
| `aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier` | 选择 YOLO/H5 镜像，由 h5py 直接读取已有 H5 权重。 |
| 同时输出分类、回归的模型 | 仍用 `classification/evaluate.py --run-dir "$RUN"`，按一起产出的各个 bundle 查看分类和回归指标。 |

数据集、权重和模型参数以各模型 [README](wangxu/models/) 为准。任务协议见[分类任务总说明](README.md)中的公共评测章节。

</details>
