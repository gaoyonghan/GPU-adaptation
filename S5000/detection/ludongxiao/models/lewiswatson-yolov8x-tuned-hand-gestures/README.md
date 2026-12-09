# lewiswatson/yolov8x-tuned-hand-gestures

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/lewiswatson-yolov8x-tuned-hand-gestures/weights/`。

```bash
bash detection/run-s5000.sh 'lewiswatson-yolov8x-tuned-hand-gestures' "$GPU" smoke
```

2026-12-07 在 S5000 GPU 5 上评测 Roboflow `hand-gestures-recognition/hand-gestures-dataset`，即 Hand gestures dataset v7（`complete_v2_416x416`）的 `valid` 全集。共 840 张图片、868 个标注框，覆盖 21 个手势类别。[数据集](https://universe.roboflow.com/hand-gestures-recognition/hand-gestures-dataset) · [模型权重](https://huggingface.co/lewiswatson/yolov8x-tuned-hand-gestures/blob/9c95d253d92827fae68169ed77456396a533517f/weights/best.pt)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理（ms/张） |
| ---: | ---: | ---: |
| 90.547694% | 99.339198% | 22.253316 |

权重、图片、标注内容和推理参数沿用存储桶内的 A100 评测。COCO bbox 评分从 1 开始编号标注记录，保留原始图像 ID、类别 ID 和框坐标。结果核验文件附有 A100 已归档预测在相同标注编号下的复算结果。

推理使用 FP32、batch size 1、输入尺寸 640、置信度 0.001、NMS IoU 0.70 和最多 300 个候选框。预热 5 次后同步计时，计时范围为模型在 GPU 上的前向计算。

在 S5000 上复跑

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/lewiswatson-yolov8x-tuned-hand-gestures'
S5000_GPU=5 bash "$model/run_validation.sh"
```

[结果核验](result/hand_gestures_v7_valid_20261207T085421Z/delivery_audit.json) · [COCO 指标](result/hand_gestures_v7_valid_20261207T085421Z/standardized_detection/metrics.json) · [逐图前向时间](result/hand_gestures_v7_valid_20261207T085421Z/forward_timings.csv) · [数据集清单](dataset_manifest.json)
