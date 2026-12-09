# facebook/detr-resnet-101-dc5 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/facebook-detr-resnet-101-dc5/weights/`。

```bash
bash detection/run-s5000.sh 'facebook-detr-resnet-101-dc5' "$GPU" smoke
```

使用官方 `model.safetensors`、图像处理配置和 Transformers 的 `DetrForObjectDetection`。ResNet-101 骨干网络的 C5 阶段使用空洞卷积。输入按官方配置等比例缩放到短边目标 800 像素、长边上限 1,333 像素。[固定检查点](https://huggingface.co/facebook/detr-resnet-101-dc5/tree/96317ca979e231bd960cb3cac31328e0165a3e94)

**Microsoft Common Objects in Context 2017 Object Detection（COCO 2017 目标检测）官方验证集 `val2017`**包含 5,000 张图、80 类。COCO bbox AP 取 IoU 0.50–0.95 的平均值，AP50 取 IoU 0.50。[COCO 评测说明](https://cocodataset.org/#detection-eval)

| AP | AP50 | 平均前向耗时 |
|---:|---:|---:|
| 44.912680% | 64.720608% | 58.981116 ms/张 |

采用 MUSA FP32、batch=1，每张卡预热 20 次后逐张同步计量模型前向。计时区间在输入传到设备之后、框后处理之前。本次使用两张 S5000 分别处理互不重叠的图像分片，合并预测后统一评分。

```bash
cd '/mnt/data/model inference for GPU adaptation'
S5000_GPUS="4 5" bash detection/ludongxiao/models/facebook-detr-resnet-101-dc5/run_validation.sh
```

[评分明细](result/coco2017_val_20261206T020142_921583939Z/standardized_detection/metrics.json) · [逐图计时](result/coco2017_val_20261206T020142_921583939Z/forward_timings.csv) · [覆盖与计时核验](result/coco2017_val_20261206T020142_921583939Z/delivery_audit.json)
