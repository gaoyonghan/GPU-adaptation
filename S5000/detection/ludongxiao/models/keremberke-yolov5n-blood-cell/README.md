# keremberke/yolov5n-blood-cell 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov5n-blood-cell/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov5n-blood-cell' "$GPU" smoke
```

使用上游 `best.pt` 评测 `blood-cell-object-detection` 完整 `valid` 划分，覆盖 73 张图、967 个标注框和血小板、红细胞、白细胞三类。 [上游模型](https://huggingface.co/keremberke/yolov5n-blood-cell) · [数据说明](../../../../dataset/blood-cell-object-detection/README.md)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 61.329614% | 89.769334% | 3.687831 ms/张 |

权重来自修订 `034105ad64bf531b567310ea3485606ebb55ba0b`，SHA-256 为 `6dfea14fe39124aae5b581bb1b42cc2219989d23c32281a339d8736592fc0602`。复用上游 YOLOv5 v7.0 源码 `915bbf294bb74c859f0b41f1c23bc395014ea679`，加载时将权重中的 `yolov5.models` 类名映射到对应的 v7.0 实现。类别名称忽略大小写后映射到原始标注的类别 ID。 [固定版本权重](https://huggingface.co/keremberke/yolov5n-blood-cell/blob/034105ad64bf531b567310ea3485606ebb55ba0b/best.pt) · [上游源码](https://github.com/ultralytics/yolov5/tree/915bbf294bb74c859f0b41f1c23bc395014ea679)

输入用 640×640 LetterBox。MUSA FP32 前向使用 batch=1、关闭 TF32、首图预热 20 次。CPU 使用按类别的多标签 NMS，置信度下限 0.001、IoU 0.65、每图最多 300 个框。统一 `detection/evaluate.py` 采用 COCO bbox 口径和 `maxDets=[1,10,100]`。计时包含同步前向和检测头解码，排除读图、预处理、传输、NMS、坐标还原和评分。

前 5 张图的 CPU/MUSA 输出逐类匹配了 1,426 个框，`xywh` 最大坐标差异为 `0.0003814697265625` 原图像素，最大置信度差异为 `6.556510925292969e-06`。见 `result/runtime_validation.json`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/keremberke-yolov5n-blood-cell'
run="$model/result/blood_cell_valid_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 5` 可检查入口。默认数据为 `dataset/blood-cell-object-detection/valid/`，运行环境已登记为 `yolov5-v7.0-cpuvision`。 [依赖清单](../../environment/yolov5-v7.0-cpuvision.txt)

本次产物位于 `result/blood_cell_valid_20261204T021216_174049676Z/`，包含摘要、原图 `xywh` 预测、逐图计时、标准评分 JSON 与 `delivery_audit.json`。
