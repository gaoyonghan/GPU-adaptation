# Mushroom Classification · A100 推理与评测

## 1. 还原共享环境

使用 NVIDIA PyTorch `25.06-py3` 容器。在同一个 Web Terminal 按顺序执行以下三段命令。已有共享环境时会跳过解压。

```bash
cd "/data/model inference for GPU adaptation/classification/zhangqiao/models/dima806--mushrooms_image_detection"

if [ ! -x /opt/venvs/zhangqiao-classification-a100/bin/python ]; then
  mkdir -p /opt/venvs
  tar -xzf "/data/model inference for GPU adaptation/classification/zhangqiao/environment/classification-a100-ngc25.06-py312.tar.gz" -C /opt/venvs
fi
/opt/venvs/zhangqiao-classification-a100/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'

if [ ! -d /opt/a100-classification/mushroom-species ]; then
  mkdir -p /opt/a100-classification
  STAGE="$(mktemp -d /opt/a100-classification/mushroom-species.XXXXXX)"
  SOURCE="/data/model inference for GPU adaptation/dataset/Mushroom-Species/dataset"
  find "$SOURCE" -mindepth 1 -maxdepth 1 -type d -print0 | xargs -0 -P 8 -I '{}' cp -R '{}' "$STAGE/"
  test "$(find "$STAGE" -type f | wc -l)" -eq 77382
  mv -T "$STAGE" /opt/a100-classification/mushroom-species
fi
```

## 2. 运行全量推理

使用第 1 步准备好的蘑菇数据集本地副本。

```bash
RUN="/data/model inference for GPU adaptation/classification/zhangqiao/models/dima806--mushrooms_image_detection/result/full_$(date +%Y%m%d_%H%M%S)"
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/zhangqiao/models/dima806--mushrooms_image_detection/inference.py" \
  --dataset "/opt/a100-classification/mushroom-species" \
  --device cuda:0 --runtime native --batch-size 32 --phase full --output-root "$RUN"
```

推理结果写入 `$RUN`。`predictions.json` 保存分类预测，`forward_timing.json` 保存前向耗时（ms/图）。

## 3. 运行评测

```bash
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/evaluate.py" \
  --run-dir "$RUN"
```

Top-1 准确率见 `$RUN/metrics.json`。

