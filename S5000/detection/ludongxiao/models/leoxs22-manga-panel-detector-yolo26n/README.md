# leoxs22/manga-panel-detector-yolo26n

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/leoxs22-manga-panel-detector-yolo26n/weights/`。

```bash
bash detection/run-s5000.sh 'leoxs22-manga-panel-detector-yolo26n' "$GPU" smoke
```

在 MTT S5000 上部署发布者的 YOLO26n `manga_panel_detector_fp32.pt` 权重。 [模型发布页](https://huggingface.co/leoxs22/manga-panel-detector-yolo26n)

数据为 **Manga109-s（v2026 标注）**全部可用页，覆盖 87 卷、8,519 张跨页图。评测包含 82,124 个分镜框和 123,212 个文字框。图像 ID、标注 SHA-256 和 COCO 评分规则与桶内 A100 记录一致。 [数据集版本](https://huggingface.co/datasets/hal-utokyo/Manga109-s)

| COCO 边界框 AP (%) | AP50 (%) | 平均同步前向 (ms/图) |
|---:|---:|---:|
| 68.276575 | 86.226522 | 6.186882 |

| 类别 | AP (%) | AP50 (%) |
|---|---:|---:|
| 分镜 `frame` | 96.143650 | 98.888535 |
| 文字 `text` | 40.409500 | 73.564509 |

FP32、640 像素目标尺寸、矩形输入、batch 1。该检查点使用常规检测头，置信度阈值为 0.001，CPU 类别感知 NMS 的 IoU 阈值为 0.50。3 张 S5000 分片推理，各预热 5 次，随后合并评分。

在 S5000 上执行以下命令可复跑。

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/leoxs22-manga-panel-detector-yolo26n'
S5000_GPUS='5 6 7' bash "$model/run_validation.sh"
```

[结果核验](result/manga109s_v2026_20261207T083413Z/delivery_audit.json) · [逐图计时](result/manga109s_v2026_20261207T083413Z/forward_timings.csv)
