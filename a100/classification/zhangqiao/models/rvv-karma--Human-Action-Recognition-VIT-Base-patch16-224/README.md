# ViT Human Action Recognition · A100 推理与评测

## 1. 还原共享环境

使用 NVIDIA PyTorch `25.06-py3` 容器。在同一个 Web Terminal 按顺序执行以下三段命令。已有共享环境时会跳过解压。

```bash
cd "/data/model inference for GPU adaptation/classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224"

if [ ! -x /opt/venvs/zhangqiao-classification-a100/bin/python ]; then
  mkdir -p /opt/venvs
  tar -xzf "/data/model inference for GPU adaptation/classification/zhangqiao/environment/classification-a100-ngc25.06-py312.tar.gz" -C /opt/venvs
fi
/opt/venvs/zhangqiao-classification-a100/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

## 2. 运行全量推理

使用共享数据集 `Human_Action_Recognition`。

```bash
RUN="/data/model inference for GPU adaptation/classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224/result/full_$(date +%Y%m%d_%H%M%S)"
/opt/venvs/zhangqiao-classification-a100/bin/python -B \
  "/data/model inference for GPU adaptation/classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224/inference.py" \
  --dataset "/data/model inference for GPU adaptation/dataset/Human_Action_Recognition" \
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

