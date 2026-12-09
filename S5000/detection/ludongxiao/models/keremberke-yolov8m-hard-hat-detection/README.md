# keremberke/yolov8m-hard-hat-detection

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8m-hard-hat-detection/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8m-hard-hat-detection' "$GPU" smoke
```

在 MTT S5000 上部署发布者的 YOLOv8m `best.pt` 权重。模型标签为 `Hardhat` 和 `NO-Hardhat`。 [上游模型](https://huggingface.co/keremberke/yolov8m-hard-hat-detection)

数据为 **Hard Hat Workers（`keremberke/hard-hat-detection` 发布版）**的 `valid` 全集，共 3,962 张图、11,174 个框。图像 ID、原始标注内容和 COCO 评价配置均与桶内 A100 记录一致。 [数据集版本](https://huggingface.co/datasets/keremberke/hard-hat-detection)

| COCO 边界框 AP (%) | AP50 (%) | 平均同步前向 (ms/图) |
|---:|---:|---:|
| 41.520807 | 79.467810 | 16.201784 |

评测采用 FP32、640 像素、batch 1、预热 5 次。置信度阈值为 0.001，类别感知 NMS IoU 为 0.45，模型后处理保留每图最多 1,000 框。计时为 GPU 同步的模型前向。

在 S5000 终端执行以下命令可复跑。

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/keremberke-yolov8m-hard-hat-detection'
S5000_GPUS=5 bash "$model/run_validation.sh"
```

[结果核验](result/hard_hat_workers_valid_20261207T082549Z/delivery_audit.json) · [逐图计时](result/hard_hat_workers_valid_20261207T082549Z/forward_timings.csv)
