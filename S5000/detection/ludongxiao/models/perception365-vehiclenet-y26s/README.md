# Perception365/VehicleNet-Y26s

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/perception365-vehiclenet-y26s/weights/`。

```bash
bash detection/run-s5000.sh 'perception365-vehiclenet-y26s' "$GPU" smoke
```

在 S5000 GPU 5、6、7 上评测 Urban Vision Hackathon Dataset 的 `UVH-26-MV / val` 全集。使用多数投票标注 `UVH-26-MV-Val.json`，共 5,297 张图片、63,497 个标注框和 14 个车辆类别。所有图片的 SHA-256 与发布版本一致。[数据集](https://huggingface.co/datasets/iisc-aim/UVH-26/tree/59f82c57821e8a54dc40bc1f42e83909dbad0b70) · [模型](https://huggingface.co/Perception365/VehicleNet-Y26s)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理（ms/张） |
| ---: | ---: | ---: |
| 47.874875% | 59.522561% | 9.460612 |

权重、样本范围、评分标注和推理参数与桶内 A100 评测一致。`516034.png` 的实际尺寸为 1620×1080，发布标注记为 1920×1080。评测保留该图和原始标注，按实际图像尺寸还原预测框。

各 GPU 使用 FP32、batch size 1、输入尺寸 640、置信度 0.001、NMS IoU 0.70 和最多 300 个候选框。每卡预热 5 次后同步计时。平均前向耗时按 5,297 张图片逐张求平均。

在 S5000 上复跑

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/perception365-vehiclenet-y26s'
S5000_GPUS='5 6 7' bash "$model/run_validation.sh"
```

[结果核验](result/uvh26_mv_val_20261207T090319Z/delivery_audit.json) · [COCO 指标](result/uvh26_mv_val_20261207T090319Z/standardized_detection/metrics.json) · [逐图前向时间](result/uvh26_mv_val_20261207T090319Z/forward_timings.csv) · [数据集清单](dataset_manifest_mv_val.json)
