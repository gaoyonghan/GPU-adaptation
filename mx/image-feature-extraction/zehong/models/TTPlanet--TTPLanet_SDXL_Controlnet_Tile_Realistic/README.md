# TTPlanet/TTPLanet_SDXL_Controlnet_Tile_Realistic

## 快速开始

在装有沐曦 C500 驱动和 Docker 的 Linux 主机上操作。准备模型代码、运行镜像、权重和评测数据。在同一个 Bash 终端按顺序粘贴命令，每步成功后再继续。

### 1. 找到项目根目录

进入你实际存放代码和数据的项目目录。根目录下应有 `image-feature-extraction/` 和 `dataset/`。例如，代码和数据都放在 `/mnt/data/shuaige/model_inference_for_adaptation` 时，先执行 `cd /mnt/data/shuaige/model_inference_for_adaptation`。然后记录当前路径并核对推理和评测入口。

```bash
PROJECT=$(pwd -P)
MODEL=image-feature-extraction/zehong/models/TTPlanet--TTPLanet_SDXL_Controlnet_Tile_Realistic
sudo ls "$PROJECT/$MODEL/inference.py" "$PROJECT/image-feature-extraction/evaluate.py"
```

将同版本的模型权重和配置放入本模型的 `weights/`，并按下列路径准备评测输入。路径以项目根目录为起点。

- 评测输入位于 `dataset/imagenet_1k_feature_bundle_1000`、`dataset/imagenet_1k_feature_bundle_1000/images`。

对比 A100 还需准备下面的基准目录，包括固定输入清单、原始特征和元数据。

```bash
sudo ls -d "$PROJECT/$MODEL/result/comparison_001/a100"/{input_manifest.jsonl,feature_index.jsonl,evaluation_config.json,features}
```

### 2. 准备镜像

下面的标签是本模型已验证的镜像版本。先检查本机是否已有该镜像。命令输出镜像 ID 后，直接进入第 3 步。

```bash
IMAGE=ccr-depth-nyuv2-zeroshot:95ewQ837-tf5-9ymc6JKc
sudo docker image inspect "$IMAGE" --format '{{.Id}}'
```

如果提示镜像不存在，向镜像维护方获取对应归档。输入归档在本机的实际路径，例如 `/data/images/ccr-depth-nyuv2-zeroshot.tar`。导入后再检查标签。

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

命令会根据上一步的卡号找到设备。容器内用 GPU 0，项目挂载到 `/project`。本次预测和评测报告写入宿主机模型目录下的 `result/mx-full_<UTC 时间戳>/`。输出目录按镜像内用户 `1003:1003` 设置写权限。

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
sudo chown 1003:1003 "$RESULT" &&
CONTAINER=$(sudo docker run -d --rm --pull never --network none --shm-size 16g \
  --device /dev/mxcd --device "$GPU_CARD" --device "$GPU_RENDER" \
  -e CUDA_VISIBLE_DEVICES=0 -e MACA_VISIBLE_DEVICES=0 \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 \
  -e MODEL="$MODEL" -v "$PROJECT:/project:ro" \
  -v "$RESULT:$RESULT" -v "$RESULT:/out" \
  -w "/project/$MODEL" --entrypoint /bin/sleep "$IMAGE" infinity)
```

如果命令没有启动容器，先确认选中的卡仍空闲。若设备路径未找到，向管理员确认该主机的设备映射。

### 5. 跑全量推理

使用镜像里的 `e07` Python，在容器内提取原 A100 固定清单的全部 1,000 张图的特征。

```bash
sudo docker exec "$CONTAINER" /opt/model-envs/e07/bin/python -B inference.py --output-root "/out/features" --batch-size 1 --num-workers 0 --warmup 0
```

### 6. 对比 A100 基准

比较相同样本的 C500 和 A100 特征。

```bash
sudo docker exec "$CONTAINER" /opt/model-envs/e07/bin/python -B /project/image-feature-extraction/evaluate.py --baseline /project/image-feature-extraction/zehong/models/TTPlanet--TTPLanet_SDXL_Controlnet_Tile_Realistic/result/comparison_001/a100 --candidate "/out/features" --output-root "/out/comparison"
```

### 7. 查看结果并关闭容器

在宿主机查看本次报告的前 100 行。

```bash
sudo head -n 100 "$RESULT/comparison/comparison_summary.json"
```

需要查看完整报告时，再执行下面的命令。

```bash
sudo cat "$RESULT/comparison/comparison_summary.json"
```

停止临时容器。预测和评测报告保存在宿主机的 `$RESULT/` 下。

```bash
sudo docker stop "$CONTAINER"
```

## 模型与输入

- 任务 `image-feature-extraction`，负责人 `zehong`。镜像 `ccr-depth-nyuv2-zeroshot:95ewQ837-tf5-9ymc6JKc`，Python 环境 `e07`。
- 权重及其配置放在本模型的 `weights/`。使用已完成评测的快照。
- 共享数据与权重准备见[资产说明](../../../../dataset/README.md)。
- 项目内评测输入位于 `dataset/imagenet_1k_feature_bundle_1000`、`dataset/imagenet_1k_feature_bundle_1000/images`。
- 另有 1 份运行资产或大文件留在共享项目中，路径见[资产清单](../../../../runtime-assets.csv)。
- 评测范围以 A100 固定清单为准，全部 1,000 张完成逐图匹配。运行统一对比需准备基准目录中的特征及元数据。
- 对比摘要记录了实现、执行设置或预处理的差异。

## C500 全量评测结果

[查看评测摘要](result/c500-full-summary.json)。

| 数据集 | 评测划分 | 样本数 | 指标 | C500 |
| --- | --- | ---: | --- | ---: |
| ImageNet-1K |  | 1000 | 余弦相似度 | 100.00% |

环境清单见[本组运行环境](../../environment/README.md)，初次运行见[项目首页](../../../../README.md)。
