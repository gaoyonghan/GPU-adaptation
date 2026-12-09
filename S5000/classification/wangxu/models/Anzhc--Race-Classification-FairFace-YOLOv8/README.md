# Anzhc--Race-Classification-FairFace-YOLOv8

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Anzhc--Race-Classification-FairFace-YOLOv8/weights/`。
同步保留归档内的 7 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 FairFace/0.25。A100 评测范围为 FairFace 0.25 validation。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Anzhc--Race-Classification-FairFace-YOLOv8/README.md`。

<!-- wx-isolated-model-start -->
## S5000 运行环境与配置

`Anzhc/Race-Classification-FairFace-YOLOv8` 使用独立环境 `wangxu_musa_yolo_h5_overlay`。该环境读取 `wangxu_musa` 的 Python
和 MUSA 版 PyTorch，并把新依赖安装到自己的 venv 目录。创建与激活命令见
[共享环境说明](../../environment/README.md)，新增依赖见 `wangxu_musa_yolo_h5_overlay.txt`。

独立 venv 装有 Ultralytics 8.4.155 与 OpenCV 4.11.0.86。沿用 A100 的 224 输入尺寸、FP32、batch 1、2 个 workers，使用原生 PyTorchBackend 加载与融合模型。A100 命令的 `--warmup 10` 未进入该分类 validator，Ultralytics 实际只做一次虚拟输入前向预热。S5000 同样用一次虚拟输入前向预热，并将其排除在计时之外。

## 运行与评分

激活独立环境后，从平台仓库根目录执行。

```bash
model='classification/wangxu/models/Anzhc--Race-Classification-FairFace-YOLOv8'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S)"
python -B "$model/inference.py" --device 4 --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。

使用 `--output-dir` 为正式复测指定新目录，使用 `--smoke` 检查少量数据。
正式运行保留预测与标注、公共评分、源代码快照、环境、运行日志和 MUSA 同步前向计时。

## 权重、数据与已知限制

原正式归档有 5 个检查点，默认在单张卡上逐个运行。用 `--variant <文件名.pt>` 可单独复测某个版本。每个版本完整复用 FairFace 0.25 validation 的 10,954 张及标签映射。各版本分别按 A100 原始预测日志的执行顺序排列，输入从原 Parquet 图像字节经 OpenCV 解码并使用 Ultralytics 分类变换。每个版本在 `result/<run-id>/variants/` 保存独立评分包，使用同一个公共评分入口。MUSA 正式前向含原生融合模型计算，和 A100 的实现、设备差异分别记录。首轮使用推定遍历顺序。正式对比使用逐版本核验后的 A100 遍历顺序。

## S5000 正式结果 full_s5000_1796436718835541220

| 权重版本 | 样本数 | Top-1 | Top-5 | 平均前向 ms/张 |
| --- | ---: | ---: | ---: | ---: |
| Race-CLS-FairFace_yolo11l.pt | 10,954 | 73.1970% | 99.2697% | 6.2994 |
| Race-CLS-FairFace_yolo11x.pt | 10,954 | 73.4891% | 99.3701% | 6.3839 |
| Race-CLS-FairFace_yolov8m.pt | 10,954 | 72.5580% | 99.3884% | 3.3211 |
| Race-CLS-FairFace_yolov8n.pt | 10,954 | 71.6907% | 99.3062% | 2.2156 |
| Race-CLS-FairFace_yolov8s.pt | 10,954 | 72.0833% | 99.3244% | 2.2085 |

结果在 [result/full_s5000_1796436718835541220/](result/full_s5000_1796436718835541220/)。
