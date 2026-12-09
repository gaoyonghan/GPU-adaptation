# mosesb/best-comic-panel-detection

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/mosesb-best-comic-panel-detection/weights/`。

```bash
bash detection/run-s5000.sh 'mosesb-best-comic-panel-detection' "$GPU" smoke
```

部署在 MTT S5000，使用上游发布的 YOLOv12x 权重 `best.pt`。 [模型与权重](https://huggingface.co/mosesb/best-comic-panel-detection/blob/bbab11504194d0b341ac3f6099f3592aa0604ae3/best.pt)

数据为 **Manga109-s** 全部 87 卷，使用 XML 标注 `v2021.12.30`，共有 8,519 张跨页图、82,124 个分镜框，包含 372 张没有分镜标注的跨页图。评分只使用 `frame` 类，保留原始跨页图尺寸和图像 ID。 [数据集说明](https://manga109.github.io/manga109-project-website/en/index.html) · [标注说明](https://manga109.github.io/manga109-project-website/en/annotations.html)

| COCO 边界框 AP (%) | AP50 (%) | 平均同步前向 (ms/图) |
|---:|---:|---:|
| 66.494400 | 82.447611 | 32.486140 |

评测使用 FP32、640 像素目标尺寸、矩形输入、batch 1、置信度 0.001、类别感知 NMS IoU 0.70。4 张 S5000 按图像分片，各预热 5 次，合并后调用项目 COCO 评分器。逐图同步前向计时在 GPU 上完成，平均值按所有图像计算。

在 S5000 上执行以下命令可复跑。

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/mosesb-best-comic-panel-detection'
bash "$model/run_validation.sh"
```

[结果核验](result/manga109s_20261207T081739Z/delivery_audit.json) · [逐图计时](result/manga109s_20261207T081739Z/forward_timings.csv)
