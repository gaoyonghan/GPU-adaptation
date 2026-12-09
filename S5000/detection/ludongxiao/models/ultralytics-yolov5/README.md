# Ultralytics/YOLOv5 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/ultralytics-yolov5/weights/`。

```bash
bash detection/run-s5000.sh 'ultralytics-yolov5' "$GPU" smoke
```

使用 Hugging Face 模型卡示例中的官方 `yolov5n.pt`。评测使用 COCO 2017 `val2017` 的全部 5,000 张图片、80 个类别和 36,781 个官方标注框。[上游模型](https://huggingface.co/Ultralytics/YOLOv5) · [COCO 数据集](https://cocodataset.org/)

| AP（IoU 0.50–0.95） | AP50 | 平均前向（ms/张） |
|---:|---:|---:|
| 28.039586% | 45.612540% | 3.750104 |

共输出 1,176,425 个预测框，同步前向累计 18.750520 秒。全量覆盖与标准评分产物已核验。

## 权重、环境与评测

- `weights/yolov5n.pt` 来自 Hugging Face 修订 `5bca797074771ecdfd6267d6e9be32ee201d937b`，SHA-256 为 `4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3`。[固定版本权重](https://huggingface.co/Ultralytics/YOLOv5/blob/5bca797074771ecdfd6267d6e9be32ee201d937b/yolov5n.pt)
- `inference/yolov5/` 使用原版 YOLOv5 v7.0 的模型与工具代码，修订 `915bbf294bb74c859f0b41f1c23bc395014ea679`。下载的源码归档 SHA-256 为 `7200142d6c35ea01b96211b26f0a7f4048479924b8c1ee2659ac4a5a38ebb009`。[上游源码](https://github.com/ultralytics/yolov5/tree/915bbf294bb74c859f0b41f1c23bc395014ea679)
- 输入为 640×640 LetterBox，batch=1，MUSA FP32，关闭 TF32。CPU 使用 v7.0 按类别的多标签 NMS，置信阈值 0.001、NMS IoU 0.65、每图最多 300 框。使用原版 COCO 类别映射和统一 `detection/evaluate.py`，按 COCO bbox 计算 AP 和 AP50，评分的 `maxDets` 为 `[1, 10, 100]`。
- 首图预热 20 次。计时包含同步 GPU 模型前向和检测头解码，排除读图、预处理、数据传输、NMS、坐标恢复、写盘和评分。
- 5 张真实 COCO 图的 CPU/MUSA 结果按类别匹配，1,074 个框全部对应。坐标最大差异为 `0.00128173828125` 像素，置信度最大差异为 `9.834766387939453e-07`。见 `result/runtime_validation.json`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/ultralytics-yolov5'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

本次使用物理卡 4。`--limit 5` 可验证入口，`--dataset` 可指向包含 `val2017/` 和 `annotations/instances_val2017.json` 的其他数据根目录。默认使用数据盘的 `dataset/coco2017/`。推理环境已登记为 `yolov5-v7.0-cpuvision`。[依赖清单](../../environment/yolov5-v7.0-cpuvision.txt)

本次产物位于 `result/coco2017_val_20261203T135100_006764074Z/`。其中 `summary.txt` 汇总指标，`predictions.json` 和 `forward_timings.csv` 分别保存原图像素 `xywh` 预测和逐图计时。`run.json` 和 `model_info.json` 记录运行参数。统一评测读取 `inference_output.json` 指向的标准目录，写入 `standardized_detection/metrics.json` 和 `evaluation_summary.json`。全量覆盖、预测格式和校验值记录在 `delivery_audit.json`。
