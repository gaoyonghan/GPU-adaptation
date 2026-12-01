# ViT Base · CIFAR-10 (aaraki) · A100 推理与评测

## 1. 还原共享环境

使用 NVIDIA PyTorch `25.06-py3` 容器。在同一个 Web Terminal 按顺序执行以下三段命令。已有共享环境时会跳过解压。

```bash
cd "/data/model inference for GPU adaptation/classification/zhangqiao/models/aaraki--vit-base-patch16-224-in21k-finetuned-cifar10"

if [ ! -x /opt/venvs/zhangqiao-classification-a100/bin/python ]; then
  mkdir -p /opt/venvs
  tar -xzf "/data/model inference for GPU adaptation/classification/zhangqiao/environment/classification-a100-ngc25.06-py312.tar.gz" -C /opt/venvs
fi
/opt/venvs/zhangqiao-classification-a100/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

## 2. 运行全量推理

使用 CIFAR-10 官方测试集的 10,000 张图。

```bash
RUN="/data/model inference for GPU adaptation/classification/zhangqiao/models/aaraki--vit-base-patch16-224-in21k-finetuned-cifar10/result/full_$(date +%Y%m%d_%H%M%S)"
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/zhangqiao/models/aaraki--vit-base-patch16-224-in21k-finetuned-cifar10/inference.py" \
  --dataset "/data/model inference for GPU adaptation/dataset/cifar-10-batches-py" \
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

