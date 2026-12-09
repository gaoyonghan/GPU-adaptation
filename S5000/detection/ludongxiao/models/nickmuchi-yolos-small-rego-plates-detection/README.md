# nickmuchi/yolos-small-rego-plates-detection

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/nickmuchi-yolos-small-rego-plates-detection/weights/`。

```bash
bash detection/run-s5000.sh 'nickmuchi-yolos-small-rego-plates-detection' "$GPU" smoke
```

在 S5000 GPU 5 上评测 Kaggle 的 Car License Plate Detection（`andrewmvd/car-plate-detection` v1），使用全部 433 张图片和 471 个车牌框。Kaggle 原始发布没有预设划分，本次结果是全集车牌单类评测。[Kaggle 数据集](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) · [模型](https://huggingface.co/nickmuchi/yolos-small-rego-plates-detection)

| 车牌 AP（IoU 0.50–0.95） | 车牌 AP50 | 平均前向推理（ms/张） |
| ---: | ---: | ---: |
| 35.276207% | 74.096639% | 15.163013 |

原始 VOC 坐标转换为 COCO 的 `[xmin, ymin, xmax - xmin, ymax - ymin]`。Kaggle 的 `licence` 和模型的 `license-plates` 映射到同一个车牌类别。在 CPU 上使用 Transformers 的 YOLOS 后处理，保留车牌预测用于 COCO bbox 评分。抽查 13 张图片，S5000 和 CPU 的车牌候选数一致。详情见结果核验。

推理采用 FP32、batch size 1，图像处理器的目标短边为 512、长边上限为 864。首图预热 5 次后同步计时，逐图统计 GPU 模型前向。

在 S5000 上复跑

```bash
model='/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/nickmuchi-yolos-small-rego-plates-detection'
S5000_GPU=5 bash "$model/run_evaluation.sh"
```

[结果核验](result/kaggle_car_plate_all_20261207T101916Z/delivery_audit.json) · [COCO 指标](result/kaggle_car_plate_all_20261207T101916Z/standardized_detection/metrics.json) · [逐图前向耗时](result/kaggle_car_plate_all_20261207T101916Z/forward_timings.csv) · [数据集清单](dataset_manifest.json)
