# keremberke/yolov5n-football

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov5n-football/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov5n-football' "$GPU" smoke
```

在 S5000 GPU 5 上评测 Football-Player-Detection（`keremberke/football-object-detection`）的 `validation` 全集。发布文件 `data/valid.zip` 包含 243 张原始图片和 4,513 个标注框，类别为 `football` 和 `player`。[数据集](https://huggingface.co/datasets/keremberke/football-object-detection/tree/788fb2722316ee7cad1ace2f6c94e563556a1d3e) · [模型](https://huggingface.co/keremberke/yolov5n-football)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理（ms/张） |
| ---: | ---: | ---: |
| 37.095086% | 61.798113% | 3.617849 |

COCO 评分从 1 开始编号标注记录，保留原始图片 ID、类别和框坐标。推理使用 FP32、batch size 1，640 长边矩形填充后为 384×640。置信度阈值为 0.001，NMS IoU 为 0.45，最多保留 1000 个候选框。预热 5 次后同步计时，统计范围为 GPU 模型前向。

在 S5000 上复跑

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/keremberke-yolov5n-football'
S5000_GPU=5 bash "$model/run_validation.sh"
```

[结果核验](result/football_valid_20261207T094422Z/delivery_audit.json) · [COCO 指标](result/football_valid_20261207T094422Z/standardized_detection/metrics.json) · [逐图前向耗时](result/football_valid_20261207T094422Z/forward_timings.csv) · [数据集清单](dataset_manifest.json)
