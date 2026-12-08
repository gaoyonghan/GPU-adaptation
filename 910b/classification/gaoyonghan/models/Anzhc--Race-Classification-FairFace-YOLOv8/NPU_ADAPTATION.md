# Anzhc--Race-Classification-FairFace-YOLOv8 NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 5 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

使用项目随附的冻结 Ultralytics 源码及 npu-e07 内的 OpenCV 动态库

单卡容器 SenseTime_910B，npu:0，npu-e07。CANN 8.5.0，torch 2.7.1+cpu，torch-npu 2.7.1.post2，torchvision 0.22.1+cpu。

## 实际修改的文件

- 修改 inference.py 和 inference/entrypoint.json，选择单个 npu:x，分开保存冒烟和全量结果。
- 修改 inference/native/run_model.py、inference/native/timing.py 和 inference/native/models.json，使用单 NPU 和同步前向计时，保留样本顺序、类别映射和评测。
- 修改 inference/output_format/classification_inventory.json，将转换阶段的模型和数据引用改为 910B 路径。更新 requirements.txt，去除 CUDA 专用依赖。
- inference.py 加载 npu-e07 自带的 OpenCV 动态库。保留冻结 Ultralytics 发布源码和原分类验证器，评测临时视图放在内存临时目录。
- 修改 inference/native/classification_capture.py，按样本 ID 复用查找表，保持原生预测及排序。
- 现有 FairFace Parquet 的 10,954 张索引图像与归档加载视图逐张比对，图像字节全部一致。
- 冻结 Ultralytics 的通用预热会对随机检测框调用 torchvision NMS，触发 CPU 回退告警。正式分类的前向与排序使用 npu:0。该预热位于计时段外。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/FairFace/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet`
  - `/data/lijianxu/classification/gaoyonghan/models/Anzhc--Race-Classification-FairFace-YOLOv8/inference/native/indices/177.jsonl`

- 评测资格 `original_exact`，FairFace 0.25 validation。

- 冒烟 /data/lijianxu/classification/gaoyonghan/models/Anzhc--Race-Classification-FairFace-YOLOv8/result/run_smoke_003
- 全量 /data/lijianxu/classification/gaoyonghan/models/Anzhc--Race-Classification-FairFace-YOLOv8/result/run_910b_001
- A100 历史基线目录名 `full_20261121_092030_2cb937`。

## 验证结果

**冒烟** [run_smoke_003](result/run_smoke_003) · [inference_output.json](result/run_smoke_003/inference_output.json) · [evaluation_summary.json](result/run_smoke_003/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m177-Race-CLS-FairFace_yolo11l](result/run_smoke_003/m177/smoke/m177-Race-CLS-FairFace_yolo11l/standardized_classification) | 10 | 10 | 80.0000% | 100.0000% | 73.3333% |
| [m177-Race-CLS-FairFace_yolo11x](result/run_smoke_003/m177/smoke/m177-Race-CLS-FairFace_yolo11x/standardized_classification) | 10 | 10 | 90.0000% | 100.0000% | 92.3810% |
| [m177-Race-CLS-FairFace_yolov8m](result/run_smoke_003/m177/smoke/m177-Race-CLS-FairFace_yolov8m/standardized_classification) | 10 | 10 | 90.0000% | 100.0000% | 92.3810% |
| [m177-Race-CLS-FairFace_yolov8n](result/run_smoke_003/m177/smoke/m177-Race-CLS-FairFace_yolov8n/standardized_classification) | 10 | 10 | 90.0000% | 100.0000% | 94.2857% |
| [m177-Race-CLS-FairFace_yolov8s](result/run_smoke_003/m177/smoke/m177-Race-CLS-FairFace_yolov8s/standardized_classification) | 10 | 10 | 70.0000% | 100.0000% | 56.6667% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m177-Race-CLS-FairFace_yolo11l](result/run_910b_001/m177/full/m177-Race-CLS-FairFace_yolo11l/standardized_classification) | 10,954 | 10,954 | 73.2244% | 99.2879% | 73.0707% |
| [m177-Race-CLS-FairFace_yolo11x](result/run_910b_001/m177/full/m177-Race-CLS-FairFace_yolo11x/standardized_classification) | 10,954 | 10,954 | 73.4526% | 99.3792% | 73.3359% |
| [m177-Race-CLS-FairFace_yolov8m](result/run_910b_001/m177/full/m177-Race-CLS-FairFace_yolov8m/standardized_classification) | 10,954 | 10,954 | 72.5215% | 99.3792% | 72.3337% |
| [m177-Race-CLS-FairFace_yolov8n](result/run_910b_001/m177/full/m177-Race-CLS-FairFace_yolov8n/standardized_classification) | 10,954 | 10,954 | 71.6907% | 99.3062% | 71.4316% |
| [m177-Race-CLS-FairFace_yolov8s](result/run_910b_001/m177/full/m177-Race-CLS-FairFace_yolov8s/standardized_classification) | 10,954 | 10,954 | 72.0833% | 99.3153% | 71.8193% |

### 已记录的固定输入、指标和性能对比

- yolo11l。冒烟 10 张，Top-1 80.0000%，Top-5 100.0000%。全量 10,954 张，Top-1 73.2244%，Top-5 99.2879%。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 10/10（100.0000%）。
  全量。按样本 ID 对齐 A100 归档，10,954 条标签一致，Top-1 预测一致 10,947/10,954（99.9361%）。Top-5 排序一致 10,931/10,954（99.7900%）。A100 Top-1 73.2518%，Top-5 99.2879%。指标变化 Top-1 -0.0274、Top-5 +0.0000 个百分点。
  910B 前向均值 3.433 ms/图。A100 归档前向均值 8.192 ms/图。两端计时方式及卡上负载可能不同。
- yolo11x。冒烟 10 张，Top-1 90.0000%，Top-5 100.0000%。全量 10,954 张，Top-1 73.4526%，Top-5 99.3792%。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 10/10（100.0000%）。
  全量。按样本 ID 对齐 A100 归档，10,954 条标签一致，Top-1 预测一致 10,951/10,954（99.9726%）。Top-5 排序一致 10,928/10,954（99.7626%）。A100 Top-1 73.4800%，Top-5 99.3792%。指标变化 Top-1 -0.0274、Top-5 +0.0000 个百分点。
  910B 前向均值 4.807 ms/图。A100 归档前向均值 8.427 ms/图。两端计时方式及卡上负载可能不同。
- yolov8m。冒烟 10 张，Top-1 90.0000%，Top-5 100.0000%。全量 10,954 张，Top-1 72.5215%，Top-5 99.3792%。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 10/10（100.0000%）。
  全量。按样本 ID 对齐 A100 归档，10,954 条标签一致，Top-1 预测一致 10,951/10,954（99.9726%）。Top-5 排序一致 10,928/10,954（99.7626%）。A100 Top-1 72.5306%，Top-5 99.3792%。指标变化 Top-1 -0.0091、Top-5 +0.0000 个百分点。
  910B 前向均值 2.415 ms/图。A100 归档前向均值 4.468 ms/图。两端计时方式及卡上负载可能不同。
- yolov8n。冒烟 10 张，Top-1 90.0000%，Top-5 100.0000%。全量 10,954 张，Top-1 71.6907%，Top-5 99.3062%。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 10/10（100.0000%）。
  全量。按样本 ID 对齐 A100 归档，10,954 条标签一致，Top-1 预测一致 10,948/10,954（99.9452%）。Top-5 排序一致 10,917/10,954（99.6622%）。A100 Top-1 71.7090%，Top-5 99.3062%。指标变化 Top-1 -0.0183、Top-5 +0.0000 个百分点。
  910B 前向均值 1.429 ms/图。A100 归档前向均值 3.392 ms/图。两端计时方式及卡上负载可能不同。
- yolov8s。冒烟 10 张，Top-1 70.0000%，Top-5 100.0000%。全量 10,954 张，Top-1 72.0833%，Top-5 99.3153%。
  冒烟。按样本 ID 对齐 A100 归档，10 条标签一致，Top-1 预测一致 10/10（100.0000%）。Top-5 排序一致 10/10（100.0000%）。
  全量。按样本 ID 对齐 A100 归档，10,954 条标签一致，Top-1 预测一致 10,946/10,954（99.9270%）。Top-5 排序一致 10,926/10,954（99.7444%）。A100 Top-1 72.0741%，Top-5 99.3153%。指标变化 Top-1 +0.0091、Top-5 +0.0000 个百分点。
  910B 前向均值 1.548 ms/图。A100 归档前向均值 3.040 ms/图。两端计时方式及卡上负载可能不同。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
