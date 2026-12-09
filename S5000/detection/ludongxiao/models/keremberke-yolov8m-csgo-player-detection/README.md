# keremberke/yolov8m-csgo-player-detection 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8m-csgo-player-detection/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8m-csgo-player-detection' "$GPU" smoke
```

使用发布者的原始 `best.pt`，评测 `keremberke/csgo-object-detection` 的完整 `valid` 划分，共 383 张图、4 类和 831 个标注框。 [上游模型](https://huggingface.co/keremberke/yolov8m-csgo-player-detection) · [共享数据说明](../../../../dataset/csgo-object-detection/README.md)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 48.539044% | 88.742920% | 16.380495 ms/张 |

权重固定在修订 `feb8c8ce0483d89649b306fb72a5ffa75a848075`，SHA-256 为 `d0fcd8f9bb695a03b296cb58da6cdda4ff5e6427e0d637c6ebb9e6a7d0205ac5`。沿用发布者的 Ultralytics 8.0.21，在 S5000 上以 MUSA FP32 执行模型。 [固定版本权重](https://huggingface.co/keremberke/yolov8m-csgo-player-detection/blob/feb8c8ce0483d89649b306fb72a5ffa75a848075/best.pt)

以 640×640 LetterBox、batch=1、关闭 TF32 运行。首图预热 20 次，逐图同步前向的计时包含检测头解码，排除预处理、数据传输、NMS 与评分。CPU 按类别应用多标签 NMS，置信度下限 0.001、IoU 0.7、每图最多保留 300 个候选。指标采用现有 `detection/evaluate.py` 的统一 COCO bbox 口径，`maxDets=[1,10,100]`。

5 张样图的 CPU/MUSA 输出逐图逐类匹配了全部 82 个预测框。最大坐标差异为 `0.00006103515625` 原图像素，最大置信度差异为 `1.1622905731201172e-06`。验证记录保存在 `result/runtime_validation.json`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/keremberke-yolov8m-csgo-player-detection'
run="$model/result/csgo_valid_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 5` 可验证入口。默认数据目录为 `dataset/csgo-object-detection/valid/`，运行环境已登记为 `ultralytics-8.0.21`。 [依赖清单](../../environment/ultralytics-8.0.21.txt)

本次产物位于 `result/csgo_valid_20261204T015537_264641128Z/`，包含 `summary.txt`、原图像素 `xywh` 预测、逐图计时、标准评分 JSON 和 `delivery_audit.json`。
