# Swin V2 Tiny · A100 推理与评测

## 1. 还原共享环境

使用 NVIDIA PyTorch `25.06-py3` 容器。在同一个 Web Terminal 按顺序执行以下三段命令。已有共享环境和 ImageNet 缓存时会跳过对应步骤。

```bash
cd "/data/model inference for GPU adaptation/classification/zhangqiao/models/microsoft--swinv2-tiny-patch4-window8-256"

if [ ! -x /opt/venvs/zhangqiao-classification-a100/bin/python ]; then
  mkdir -p /opt/venvs
  tar -xzf "/data/model inference for GPU adaptation/classification/zhangqiao/environment/classification-a100-ngc25.06-py312.tar.gz" -C /opt/venvs
fi
/opt/venvs/zhangqiao-classification-a100/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'

if [ ! -f /opt/a100-classification/imagenet-1k/cache_complete.json ]; then
  /opt/venvs/zhangqiao-classification-a100/bin/python -B \
    "/data/model inference for GPU adaptation/classification/zhangqiao/environment/stage_imagenet.py"
fi
```

## 2. 运行全量推理

ImageNet-1K 验证集包含 50,000 张图。以下命令使用第 1 步准备好的本地缓存。

```bash
RUN="/data/model inference for GPU adaptation/classification/zhangqiao/models/microsoft--swinv2-tiny-patch4-window8-256/result/full_$(date +%Y%m%d_%H%M%S)"
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/zhangqiao/models/microsoft--swinv2-tiny-patch4-window8-256/inference.py" \
  --dataset "/opt/a100-classification/imagenet-1k/val" --manifest "/opt/a100-classification/imagenet-1k/hf_labels.csv" --synsets "/data/model inference for GPU adaptation/dataset/imagenet-1k/imagenet1k_synsets.txt" \
  --device cuda:0 --runtime native --batch-size 32 --workers 4 --warmup 1 --progress-every 100 --phase full --output-root "$RUN"
```

推理结果写入 `$RUN`。`standardized_classification/predictions.json` 保存分类预测，`summary.json` 保存前向耗时（ms/图）。

## 3. 运行评测

```bash
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/evaluate.py" \
  --run-dir "$RUN"
```

Top-1 准确率见 `$RUN/standardized_classification/metrics.json`。

