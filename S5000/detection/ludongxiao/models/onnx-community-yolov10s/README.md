# onnx-community/yolov10s 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/onnx-community-yolov10s/weights/`。

```bash
bash detection/run-s5000.sh 'onnx-community-yolov10s' "$GPU" smoke
```

使用发布者原始 FP32 ONNX，评测覆盖 COCO 2017 `val2017` 全部 5,000 张图片、80 个类别和 36,781 个官方标注框。[模型发布页](https://huggingface.co/onnx-community/yolov10s)

| AP（IoU 0.50–0.95） | AP50 | 平均前向（ms/张） |
|---:|---:|---:|
| 46.145597% | 62.950705% | 8.482176 |

共输出 1,500,000 个预测框，同步前向累计 42.410878 秒。已核对逐图覆盖、类别映射、权重与标注校验值。

## 权重、推理与计时

- 权重为 `weights/model.onnx`，来自发布修订 `7485ebdc9f6c8ffe6396a5b1ae02c09ac173be0c` 的 `onnx/model.onnx`，SHA-256 为 `e2df1b4f5190e1ab4b7305181b2a80eb84ed7cc36d11aee0318781e91b0ad0b8`。同目录保留原始 `config.json` 和 `preprocessor_config.json`。[固定版本 ONNX](https://huggingface.co/onnx-community/yolov10s/blob/7485ebdc9f6c8ffe6396a5b1ae02c09ac173be0c/onnx/model.onnx)
- 实际后端为 PyTorch/MUSA。`inference/graph_runtime.py` 沿用此前 YOLOv10m 的算子对应关系，执行原始 ONNX opset 13 图的 317 个节点和 193 个 initializer。图内两阶段 TopK 使用 MUSA 稳定降序排序，精确同分时原始索引较小的候选优先。
- 以 Pillow RGB 双线性方式等比例缩放，最长边 640，除以 255，再在右侧和底部补零到 640×640。尺寸取整遵循此前 YOLOv10m 使用的 Transformers.js 处理规则。[发布预处理配置](https://huggingface.co/onnx-community/yolov10s/blob/7485ebdc9f6c8ffe6396a5b1ae02c09ac173be0c/preprocessor_config.json)
- 图输出为 `[1,300,6]`，每行为 `xmin, ymin, xmax, ymax, score, label_index`。沿用 YOLOv10m 的评分配置，保留正分数和正面积的框，直接按实际缩放比例还原到原图像素坐标。图内 TopK 完成候选筛选，统一 COCO bbox AP 评分使用 `maxDets=[1,10,100]`。
- FP32、batch=1，关闭 TF32，首图预热 20 次。同步前向计时包含检测头和图内 TopK，排除读图、预处理、传输、坐标还原、写盘和评分。

3 张真实 COCO 图用同一输入对照原始 ONNX 的 ONNX Runtime CPU 输出。PyTorch CPU 和 MUSA 的 900 行原始输出均通过逐类配对验证。MUSA 的框坐标最大差异为 `0.00079345703125` 输入像素，最大置信度差异为 `1.7881393432617188e-06`。详见 `result/runtime_validation.json`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/onnx-community-yolov10s'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

本次全量使用物理卡 4。`--limit 5` 可验证入口，`--dataset` 可指定包含 `val2017/` 和 `annotations/instances_val2017.json` 的数据根目录。默认使用数据盘 `dataset/coco2017/`。模型已登记到共享 ONNX/PyTorch/MUSA 环境。 [依赖清单](../../environment/onnx-1.18.0-ort-1.22.1-cpuvision.txt)

本次结果位于 `result/coco2017_val_20261203T141137_121929620Z/`。`summary.txt` 汇总指标，`predictions.json` 保存原图像素 `xywh` 预测，`forward_timings.csv` 保存逐图计时，`run.json` 和 `model_info.json` 记录本次配置。统一评测输出 `standardized_detection/metrics.json` 与 `evaluation_summary.json`，全量覆盖和校验值记录在 `delivery_audit.json`。
