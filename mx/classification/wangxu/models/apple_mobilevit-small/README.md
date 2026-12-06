# apple/mobilevit-small

## 快速开始

在装有沐曦 C500 驱动和 Docker 的 Linux 主机上操作。准备模型代码、运行镜像、权重和评测数据。在同一个 Bash 终端按顺序粘贴命令，每步成功后再继续。

### 1. 找到项目根目录

进入你实际存放代码和数据的项目目录。根目录下应有 `classification/` 和 `dataset/`。例如，代码和数据都放在 `/mnt/data/shuaige/model_inference_for_adaptation` 时，先执行 `cd /mnt/data/shuaige/model_inference_for_adaptation`。然后记录当前路径并核对推理和评测入口。

```bash
PROJECT=$(pwd -P)
MODEL=classification/wangxu/models/apple_mobilevit-small
ls "$PROJECT/$MODEL/inference.py" "$PROJECT/classification/evaluate.py"
```

权重放在模型的 `weights/`。验证图片、清单和类别映射放在 `dataset/imagenet-1k/`。推理入口会校验权重、清单和图片，复现历史成绩需要同一份评测资产。

```bash
ls "$PROJECT/$MODEL/weights/"{pytorch_model.bin,config.json,preprocessor_config.json,model_files.sha256}
ls -d "$PROJECT/dataset/imagenet-1k/"{val,hf_labels.csv,imagenet1k_synsets.txt}
```

### 2. 准备镜像

下面的标签是本模型已验证的镜像版本。先检查本机是否已有该镜像。命令输出镜像 ID 后，直接进入第 3 步。

```bash
IMAGE=mx-model-envs:20261204-e07-class-mask-zeroshot-Y9RpwQhE
sudo docker image inspect "$IMAGE" --format '{{.Id}}'
```

如果提示镜像不存在，向镜像维护方获取对应归档。输入归档在本机的实际路径，例如 `/data/images/mx-model-envs.tar`。导入后再检查标签。

```bash
read -r -p '镜像归档路径: ' IMAGE_ARCHIVE
sudo docker load -i "$IMAGE_ARCHIVE" &&
sudo docker image inspect "$IMAGE" --format '{{.Id}}'
```

### 3. 选择空闲 GPU

查看 GPU 列表，按提示输入卡号，比如 `2`。看到 `no process found` 表示这张卡当前空闲，可以继续。若列出了进程，重新执行这段命令并选另一张卡。

```bash
sudo mx-smi
read -r -p '请输入 GPU 卡号（例如 2） ' GPU
sudo mx-smi --show-process -i "$GPU"
```

### 4. 启动临时容器

命令会根据上一步的卡号找到设备。容器内用 GPU 0，项目挂载到 `/project`。本次预测和评测报告写入宿主机模型目录下的 `result/mx-full_<UTC 时间戳>/`。

```bash
GPU_PCI=$(sudo mx-smi -L | awk -v gpu="GPU#$GPU" '$1 == gpu {print $3}')
GPU_CARD=$(readlink -e "/dev/dri/by-path/pci-$GPU_PCI-card")
GPU_RENDER=$(readlink -e "/dev/dri/by-path/pci-$GPU_PCI-render")
RESULT="$PROJECT/$MODEL/result/$(date -u +mx-full_%Y%m%dT%H%M%S_%NZ)"
CONTAINER=
GPU_STATUS=$(sudo mx-smi --show-process -i "$GPU")
[[ "$GPU" =~ ^[0-9]+$ && "$GPU_STATUS" == *"no process found"* ]] &&
test -c "$GPU_CARD" && test -c "$GPU_RENDER" &&
test -f "$PROJECT/$MODEL/inference.py" &&
sudo mkdir -p "$PROJECT/$MODEL/result" &&
sudo mkdir -m 0755 "$RESULT" &&
CONTAINER=$(sudo docker run -d --rm --pull never --network none --shm-size 16g \
  --device /dev/mxcd --device "$GPU_CARD" --device "$GPU_RENDER" \
  -e CUDA_VISIBLE_DEVICES=0 -e MACA_VISIBLE_DEVICES=0 \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 \
  -e MODEL="$MODEL" -v "$PROJECT:/project:ro" \
  -v "$RESULT:/project/$MODEL/result" \
  -w "/project/$MODEL" --entrypoint /bin/sleep "$IMAGE" infinity)
```

如果命令没有启动容器，先确认选中的卡仍空闲。若设备路径未找到，向管理员确认该主机的设备映射。

### 5. 跑全量推理

使用镜像里的 `e07` Python，对 ImageNet-1K 验证集的 50,000 张图跑推理。

```bash
PY=/opt/model-envs/e07/bin/python
RUN="/project/$MODEL/result/run"
sudo docker exec "$CONTAINER" "$PY" -B inference.py --output-dir "$RUN"
```

### 6. 运行统一评测

推理成功后，把本次的输出目录交给分类评测入口。

```bash
sudo docker exec "$CONTAINER" "$PY" -B /project/classification/evaluate.py --run-dir "$RUN"
```

### 7. 查看结果并关闭容器

在宿主机先查看报告的前 100 行。指标在 `results[0].metrics`，`top1_accuracy` 和 `top5_accuracy` 以小数记录，例如 `0.7812` 表示 78.12%。

```bash
sudo head -n 100 "$RESULT/run/evaluation_summary.json"
```

需要查看完整报告时，再执行下面的命令。

```bash
sudo cat "$RESULT/run/evaluation_summary.json"
```

停止临时容器。预测和评测报告保存在宿主机的 `$RESULT/` 下。

```bash
sudo docker stop "$CONTAINER"
```

## 模型与输入

- 任务 `classification`，负责人 `wangxu`。镜像 `mx-model-envs:20261204-e07-class-mask-zeroshot-Y9RpwQhE`，Python 环境 `e07`。
- 权重及其配置放在本模型的 `weights/`。使用已完成评测的快照。
- 共享数据与权重准备见[资产说明](../../../../dataset/README.md)。
- 项目内评测输入位于 `dataset/imagenet-1k/val`、`dataset/imagenet-1k`。

## C500 全量评测结果

[查看评测摘要](result/c500-full-summary.json)。

| 数据集 | 评测划分 | 样本数 | 指标 | C500 |
| --- | --- | ---: | --- | ---: |
| ImageNet-1K validation |  | 50000 | ACC | 78.12% |

环境清单见[本组运行环境](../../environment/README.md)，初次运行见[项目首页](../../../../README.md)。
