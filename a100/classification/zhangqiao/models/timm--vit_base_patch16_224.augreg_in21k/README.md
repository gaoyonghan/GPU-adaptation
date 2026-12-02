# ViT Base AugReg IN21K · A100 推理与评测

## 1. 还原共享环境

使用 NVIDIA PyTorch `25.06-py3` 容器。在同一个 Web Terminal 按顺序执行以下三段命令。已有共享环境和 ImageNet 缓存时会跳过对应步骤。

```bash
cd "/data/model inference for GPU adaptation/classification/zhangqiao/models/timm--vit_base_patch16_224.augreg_in21k"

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
RUN="/data/model inference for GPU adaptation/classification/zhangqiao/models/timm--vit_base_patch16_224.augreg_in21k/result/full_$(date +%Y%m%d_%H%M%S)"
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/zhangqiao/models/timm--vit_base_patch16_224.augreg_in21k/inference.py" \
  --dataset "/opt/a100-classification/imagenet-1k" \
  --device cuda:0 --runtime native --batch-size 32 --phase full --output-root "$RUN"
```

推理结果写入 `$RUN`。`global-21843/` 和 `restricted-999/` 分别保存两个分类范围的预测，`forward_timing.json` 保存前向耗时（ms/图）。

## 3. 运行评测

```bash
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/evaluate.py" \
  --run-dir "$RUN"
```

两个评测范围的 Top-1 准确率分别见 `$RUN/global-21843/metrics.json` 和 `$RUN/restricted-999/metrics.json`。

