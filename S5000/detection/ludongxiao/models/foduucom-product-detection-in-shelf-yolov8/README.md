# foduucom/product-detection-in-shelf-yolov8 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/foduucom-product-detection-in-shelf-yolov8/weights/`。

```bash
bash detection/run-s5000.sh 'foduucom-product-detection-in-shelf-yolov8' "$GPU" smoke
```

本次使用 **SKU-110K_fixed（Store Keeping Unit 110K 密集货架商品检测数据集）公开测试集 `test`** 的全部 2,936 张图和 431,546 个标注框。数据集的 `object` 类映射为模型的 `product`，模型的 `empty` 类在该划分中无评测标注。模型卡未公开原评测集的名称和划分。[SKU-110K 官方数据集](https://github.com/eg4000/SKU110K_CVPR19) · [FODUU AI 模型卡](https://huggingface.co/foduucom/product-detection-in-shelf-yolov8)

| 评分协议 | AP（IoU 0.50–0.95） | AP50 |
|---|---:|---:|
| 项目统一 COCO bbox（每图最多 100 个检测参与评分） | 8.601456% | 22.363342% |
| CVPR 2020 Retail-Vision SKU-110K 竞赛评分器（VOC 积分 AP） | 9.805500% | 25.906223% |

**平均前向耗时 9.644157 ms/张。** 使用发布的 YOLOv8s `best.pt`、Ultralytics 8.0.43、FP32、batch=1 和 640 像素输入。按原生预测流程使用置信度 0.001、类别感知 NMS IoU 0.70，每图最多保留 1,000 个检测。原生 NMS 在 CPU 上执行，计时覆盖 20 次预热后的逐图同步模型前向。三个分片各由一张 S5000 运行。测试集中已知的截断图 `test_274.jpg` 按项目既有解码方式纳入。两个评分器使用同一批商品预测。[固定检查点](https://huggingface.co/foduucom/product-detection-in-shelf-yolov8/blob/48a6547e805b83b05cfb0b48d0aaac98707bf04a/best.pt) · [原竞赛评测代码](https://github.com/retailvisionworkshop/retailvisionworkshop.github.io/blob/9303b450077244fb8c7729717b67c2da6c807819/_data/densely_packed_eval_2020-02-06.zip)

```bash
cd '/mnt/data/model inference for GPU adaptation'
S5000_GPUS="5 6 7" bash detection/ludongxiao/models/foduucom-product-detection-in-shelf-yolov8/run_validation.sh
```

[COCO 评分](result/sku110k_fixed_test_20261206T022625_403502945Z/standardized_detection/metrics.json) · [竞赛评分](result/sku110k_fixed_test_20261206T022625_403502945Z/challenge_metrics.json) · [逐图前向计时](result/sku110k_fixed_test_20261206T022625_403502945Z/forward_timings.csv) · [覆盖与计时核验](result/sku110k_fixed_test_20261206T022625_403502945Z/delivery_audit.json)
