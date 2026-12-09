# keremberke/yolov8n-csgo-player-detection

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8n-csgo-player-detection/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8n-csgo-player-detection' "$GPU" smoke
```

2026-12-07 在 S5000 GPU 5 评测 [keremberke/csgo-object-detection](https://huggingface.co/datasets/keremberke/csgo-object-detection/tree/77828c01279313d129743cbc8bdc71f6931873eb) 的 `valid` 全集。共 383 张图片和 831 个标注框，包含 57 张无标注图片。权重为模型发布页的 [best.pt](https://huggingface.co/keremberke/yolov8n-csgo-player-detection/blob/d9770b17f436ed28acc6990ba7b8f24f2c7bb917/best.pt)。

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理（ms/张） |
| ---: | ---: | ---: |
| 43.909234% | 82.302622% | 6.402760 |

使用 COCO bbox 评测。图像、类别和框坐标与桶内 A100 归档一致。COCO 评分沿用 S5000 的标注，标注记录 ID 从 1 开始。

推理采用 FP32，batch size 为 1，输入尺寸为 640，置信度阈值为 0.001，NMS IoU 为 0.45，最多保留 1000 个候选框。预热 5 次后在 GPU 上同步计时，计时范围为模型前向，预处理与 NMS 在计时区间之外。

在 S5000 上复跑

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/keremberke-yolov8n-csgo-player-detection'
S5000_GPU=5 bash "$model/run_validation.sh"
```

默认在模型目录的 `result/` 中创建带时间戳的运行目录。结果与核验数据见 [本次运行](result/csgo_valid_20261207T084441Z/delivery_audit.json)、[COCO 指标](result/csgo_valid_20261207T084441Z/standardized_detection/metrics.json)和[逐图前向时间](result/csgo_valid_20261207T084441Z/forward_timings.csv)。
