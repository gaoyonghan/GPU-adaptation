# foduucom/plant-leaf-detection-and-classification 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/foduucom-plant-leaf-detection-and-classification/weights/`。

```bash
bash detection/run-s5000.sh 'foduucom-plant-leaf-detection-and-classification' "$GPU" smoke
```

使用发布的 YOLOv8s 权重 `best.pt` 和 Ultralytics 8.0.43。S5000 运行目录为 `/mnt/data/model inference for GPU adaptation/detection/ludongxiao/models/foduucom-plant-leaf-detection-and-classification/`。[固定检查点](https://huggingface.co/foduucom/plant-leaf-detection-and-classification/blob/fe7b672ca4719fb7eb1b8c677c24631342a24022/best.pt)

评测数据为 **PlantDoc Object Detection Dataset（PlantDoc 植物病害图像目标检测数据集）官方 `TEST` 划分的共同类别子集**。沿用项目的固定 237 图清单和 446 个原标注框，按植物种类对齐到模型的 12 个有标注类别。模型卡未公开原评测集的名称和划分。[PlantDoc 官方数据集](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) · [FODUU AI 模型卡](https://huggingface.co/foduucom/plant-leaf-detection-and-classification)

| AP（边界框 IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 32.575790% | 40.218241% | 9.147333 ms/张 |

采用原版 Ultralytics 的 640 像素矩形验证预处理、FP32、batch=1、置信度阈值 0.001、NMS IoU 0.70。预热 20 次后逐张同步计量 MUSA 模型前向。NMS 使用 torchvision CPU 实现，评分使用项目的 COCO 边界框协议，AP 按有标注的 12 类平均。旧版 Ultralytics 的配置文件放在模型目录内。

```bash
cd '/mnt/data/model inference for GPU adaptation'
MUSA_VISIBLE_DEVICES=5 bash detection/ludongxiao/models/foduucom-plant-leaf-detection-and-classification/run_validation.sh
```

[统一评分明细](result/plantdoc_test_20261206T021850_627241874Z/standardized_detection/metrics.json) · [逐图前向计时](result/plantdoc_test_20261206T021850_627241874Z/forward_timings.csv) · [样本和指标核验](result/plantdoc_test_20261206T021850_627241874Z/delivery_audit.json)
