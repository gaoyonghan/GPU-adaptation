# qihoo360/360LayoutAnalysis

## 快速开始

在装有沐曦 C500 驱动和 Docker 的 Linux 主机上操作。准备模型代码、运行镜像、权重和评测数据。在同一个 Bash 终端按顺序粘贴命令，每步成功后再继续。

### 1. 找到项目根目录

进入你实际存放代码和数据的项目目录。根目录下应有 `detection/` 和 `dataset/`。例如，代码和数据都放在 `/mnt/data/shuaige/model_inference_for_adaptation` 时，先执行 `cd /mnt/data/shuaige/model_inference_for_adaptation`。然后记录当前路径并核对推理和评测入口。

```bash
PROJECT=$(pwd -P)
MODEL=detection/gaoyonghan/models/qihoo360--360LayoutAnalysis
sudo ls "$PROJECT/$MODEL/inference.py" "$PROJECT/mx-validation/detection61_20261205/framework/run_inference.py" "$PROJECT/mx-validation/detection61_20261205/framework/evaluate.py"
```

将同版本的模型权重和配置放入本模型的 `weights/`，并按下列路径准备评测输入。路径以项目根目录为起点。

- 评测输入位于 `dataset/publaynet_val`、`dataset/publaynet_val/data`。

同时准备原批测作业配置、图片清单和评测配置引用的标注。

```bash
sudo ls "$PROJECT/mx-validation/detection61_20261205/jobs/41-1"/{infer.json,eval.json,images.jsonl} "$PROJECT/mx-validation/detection61_20261205/jobs/41-2"/{infer.json,eval.json,images.jsonl} "$PROJECT/mx-validation/detection61_20261205/jobs/41-3"/{infer.json,eval.json,images.jsonl} "$PROJECT/mx-validation/detection61_20261205/jobs/41-4"/{infer.json,eval.json,images.jsonl}
```


### 2. 准备镜像

下面的标签是本模型已验证的镜像版本。先检查本机是否已有该镜像。命令输出镜像 ID 后，直接进入第 3 步。

```bash
IMAGE=mx-model-envs:20261129-e26-detection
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
sudo test -f "$PROJECT/$MODEL/inference.py" &&
sudo mkdir -p "$PROJECT/$MODEL/result" &&
sudo mkdir -m 0755 "$RESULT" &&
CONTAINER=$(sudo docker run -d --rm --pull never --network none --shm-size 16g \
  --device /dev/mxcd --device "$GPU_CARD" --device "$GPU_RENDER" \
  -e CUDA_VISIBLE_DEVICES=0 -e MACA_VISIBLE_DEVICES=0 \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 \
  -e MODEL="$MODEL" -v "$PROJECT:/project:ro" \
  -v "$RESULT:$RESULT" -v "$RESULT:/out" \
  -w "/project/mx-validation/detection61_20261205/framework" --entrypoint /bin/sleep "$IMAGE" infinity)
```

如果命令没有启动容器，先确认选中的卡仍空闲。若设备路径未找到，向管理员确认该主机的设备映射。

### 5. 跑全量推理

使用镜像里的 `e26` Python，按下方所列的评测范围运行推理。

```bash
sudo docker exec -i "$CONTAINER" /bin/bash -e -s <<'MX_RUN'
mkdir -p /out/41-1
/opt/model-envs/e26/bin/python -B run_inference.py --config /project/mx-validation/detection61_20261205/jobs/41-1/infer.json --output /out/41-1/predictions.jsonl
mkdir -p /out/41-2
/opt/model-envs/e26/bin/python -B run_inference.py --config /project/mx-validation/detection61_20261205/jobs/41-2/infer.json --output /out/41-2/predictions.jsonl
mkdir -p /out/41-3
/opt/model-envs/e26/bin/python -B run_inference.py --config /project/mx-validation/detection61_20261205/jobs/41-3/infer.json --output /out/41-3/predictions.jsonl
mkdir -p /out/41-4
/opt/model-envs/e26/bin/python -B run_inference.py --config /project/mx-validation/detection61_20261205/jobs/41-4/infer.json --output /out/41-4/predictions.jsonl
MX_RUN
```

### 6. 运行统一评测

用统一检测框架按原全量评测配置给刚生成的预测打分。

```bash
sudo docker exec -i "$CONTAINER" /bin/bash -e -s <<'MX_RUN'
/opt/model-envs/e26/bin/python -B evaluate.py --config /project/mx-validation/detection61_20261205/jobs/41-1/eval.json --predictions /out/41-1/predictions.jsonl --output /out/41-1/metrics.json
/opt/model-envs/e26/bin/python -B evaluate.py --config /project/mx-validation/detection61_20261205/jobs/41-2/eval.json --predictions /out/41-2/predictions.jsonl --output /out/41-2/metrics.json
/opt/model-envs/e26/bin/python -B evaluate.py --config /project/mx-validation/detection61_20261205/jobs/41-3/eval.json --predictions /out/41-3/predictions.jsonl --output /out/41-3/metrics.json
/opt/model-envs/e26/bin/python -B evaluate.py --config /project/mx-validation/detection61_20261205/jobs/41-4/eval.json --predictions /out/41-4/predictions.jsonl --output /out/41-4/metrics.json
MX_RUN
```

### 7. 查看结果并关闭容器

在宿主机列出本次报告的路径，并查看每份报告的前 100 行。

```bash
sudo find "$RESULT" -mindepth 2 -maxdepth 2 -name metrics.json -print -exec head -n 100 {} \;
```

需要查看完整报告时，再执行下面的命令。

```bash
sudo find "$RESULT" -mindepth 2 -maxdepth 2 -name metrics.json -print -exec cat {} \;
```

停止临时容器。预测和评测报告保存在宿主机的 `$RESULT/` 下。

```bash
sudo docker stop "$CONTAINER"
```

## 模型与输入

- 任务 `detection`，负责人 `gaoyonghan`。镜像 `mx-model-envs:20261129-e26-detection`，Python 环境 `e26`。
- 权重及其配置放在本模型的 `weights/`。使用已完成评测的快照。
- 共享数据与权重准备见[资产说明](../../../../dataset/README.md)。
- 项目内评测输入位于 `dataset/publaynet_val`、`dataset/publaynet_val/data`。
- 另有 46 份运行资产或大文件留在共享项目中，路径见[资产清单](../../../../runtime-assets.csv)。

## C500 全量评测结果

[查看评测摘要](result/c500-full-summary.json)。

| 数据集 | 评测划分 | 样本数 | 指标 | C500 |
| --- | --- | ---: | --- | ---: |
| 检测批测清单 publaynet_val · paper_on_academic |  | 215 | AP | 35.79% |
| 检测批测清单 publaynet_val · paper_on_textbook |  | 159 | AP | 19.77% |
| 检测批测清单 publaynet_val · report_on_academic |  | 215 | AP | 39.69% |
| 检测批测清单 publaynet_val · report_on_textbook |  | 159 | AP | 26.95% |

环境清单见[本组运行环境](../../environment/README.md)，初次运行见[项目首页](../../../../README.md)。
