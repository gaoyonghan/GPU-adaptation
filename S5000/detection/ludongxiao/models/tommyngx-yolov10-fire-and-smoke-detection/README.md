# TommyNgx YOLOv10 火焰与烟雾检测在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/tommyngx-yolov10-fire-and-smoke-detection/weights/`。

```bash
bash detection/run-s5000.sh 'tommyngx-yolov10-fire-and-smoke-detection' "$GPU" smoke
```

使用 `TommyNgx/YOLOv10-Fire-and-Smoke-Detection` 发布的 `best.pt`。作者公开 Space 中的文件与模型仓库的 SHA-256 完全一致，校验值为 `5f4bf49497480dcb78baeeefbf12119e4b45344d5644aa2bbed1a20017e14ca8`。原检查点由 Ultralytics 8.2.59 训练，检测头为端到端 `v10Detect`。 [模型卡](https://huggingface.co/TommyNgx/YOLOv10-Fire-and-Smoke-Detection) · [作者发布的权重](https://huggingface.co/spaces/TommyNgx/YOLOv10-Fire-and-Smoke-Detection/blob/d49072e58d2ca32f22f9e033aa68278bc7119a77/best.pt)

本次沿用项目既有的 **ISFire-4（Indoor Fire and Smoke Detection Dataset）完整测试集（test）**，包含 703 张图和 1,078 个标注框。蓝色火焰、黄橙色火焰归并为 Fire（543 框），黑烟、白灰烟归并为 Smoke（535 框）。图像字节和框坐标来自既有项目归档 `Dataset.zip`，SHA-256 为 `fb90a9bfed10f3f00529e2a8d8c512d5f92d8d2e19baac8135e6bdb751722ce9`。本次为公开替代数据集评测，模型卡的自报结果使用其 Fire and Smoke Dataset。 [ISFire-4 数据论文](https://doi.org/10.1371/journal.pone.0362869)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 25.772309% | 48.411620% | 22.738245 ms/张 |

评测使用原生 Ultralytics 矩形验证预处理，标称尺寸为 640，stride 对齐和验证填充后实际输入为 672×672。原生端到端检测头输出候选框，评分仅按置信度大于 0.001 筛选。项目使用 `pycocotools.COCOeval` 计算两类的 bbox AP（IoU 0.50–0.95）和 AP50。

推理使用 MUSA FP32、batch=1、Ultralytics 8.4.113，关闭 TF32。预热 20 次后逐图在前向前后同步 GPU。读图、预处理、传输和输出过滤在计时之外。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/tommyngx-yolov10-fire-and-smoke-detection'
MUSA_VISIBLE_DEVICES=5 bash "$model/run_validation.sh"
```

完整测试包位于数据盘 `dataset/isfire-4/archives/Dataset.zip`。运行目录保存 COCO 标注、预测框、逐图计时和评分 JSON。

[结果摘要](result/isfire4_test_20261205T023524_012586249Z/summary.txt) · [评分 JSON](result/isfire4_test_20261205T023524_012586249Z/standardized_detection/metrics.json) · [逐图计时](result/isfire4_test_20261205T023524_012586249Z/forward_timings.csv) · [交付核验](result/isfire4_test_20261205T023524_012586249Z/delivery_audit.json)

## 按存储桶评分标注复跑

核对确认两边使用同一 ISFire-4 测试集，旧 S5000 标注转换与桶内评分文件最大坐标差为 0.000022888 像素。新运行直接读取桶内评分标注，SHA-256 为 `26cc6e0891ad65cef3b1eeb17f5863f5937ace024aa6ba275acb9b637f3c85c5`。

| AP | AP50 | 平均同步前向耗时 |
|---:|---:|---:|
| 25.772309% | 48.411620% | 22.753473 ms/张 |

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/tommyngx-yolov10-fire-and-smoke-detection'
run="$model/result/isfire4_bucket_repeat_$(date -u +%Y%m%dT%H%M%SZ)"
MUSA_VISIBLE_DEVICES=5 bash "$model/run_validation.sh" "$PWD/$run" "$PWD/dataset/isfire-4/annotations.bucket-scored.json"
```

[桶内标注复跑结果](result/isfire4_test_bucket_scored_20261206T095751_606683245Z/summary.txt) · [逐图前向计时](result/isfire4_test_bucket_scored_20261206T095751_606683245Z/forward_timings.csv)
