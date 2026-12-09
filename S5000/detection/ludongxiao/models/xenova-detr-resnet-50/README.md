# Xenova/detr-resnet-50 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/xenova-detr-resnet-50/weights/`。

```bash
bash detection/run-s5000.sh 'xenova-detr-resnet-50' "$GPU" smoke
```

使用 `onnx/model.onnx` 的原始 FP32 图与原发布预处理配置。评测采用 **Microsoft COCO 2017 Object Detection 验证集（val2017）** 全部 5,000 张图和 80 类。 [固定 ONNX 权重](https://huggingface.co/Xenova/detr-resnet-50/blob/8be7ab59ff663484ee9ba2e8d8f267330d5ad03e/onnx/model.onnx)

使用 onnx2torch 1.5.15 将 opset 12 图映射到 PyTorch/MUSA。图中的两处 CumSum 均省略了 `reverse` 属性，按 ONNX 规范使用正向累加。按发布配置缩放和归一化图像，使用 64×64 全一 `pixel_mask`。同输入抽查的 3 张 COCO 图中，MUSA 与 ONNX Runtime CPU 的最大 logits 差为 0.000381，归一化框坐标最大差为 0.000072。

采用 MUSA FP32、batch=1，预热 20 次后逐图同步计量模型前向。框恢复到原始图像像素后使用 COCO bbox 协议评分。

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 42.074554% | 62.317989% | 94.794842 ms/张 |

```bash
cd '/mnt/data/model inference for GPU adaptation'
S5000_GPUS=6 bash detection/ludongxiao/models/xenova-detr-resnet-50/run_validation.sh
```

[评分明细](result/coco2017_val_20261206T012155_079799314Z/standardized_detection/metrics.json) · [逐图计时](result/coco2017_val_20261206T012155_079799314Z/forward_timings.csv)
