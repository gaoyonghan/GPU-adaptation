# keremberke/yolov8m-forklift-detection 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8m-forklift-detection/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8m-forklift-detection' "$GPU" smoke
```

使用上游原始 `best.pt`，验证 `keremberke/forklift-object-detection` 的完整 `valid` 划分。84 张图、171 个标注框及 `forklift`、`person` 两类均参与评分。 [模型](https://huggingface.co/keremberke/yolov8m-forklift-detection) · [共享数据](../../../../dataset/forklift-object-detection/README.md)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 58.087947% | 83.796542% | 16.326296 ms/张 |

权重来自修订 `6ec7a4f19deca016c4f6f5d87b8e90b98b5ec415`，SHA-256 为 `3d73d1d206bc763ceb26d705621c8442ee39c3449e9251951fa7f86994f1e571`。使用 Ultralytics 8.0.21、640×640 LetterBox、MUSA FP32、batch=1，关闭 TF32。恢复原图坐标时使用 LetterBox 的实际整数填充量。 [固定版本权重](https://huggingface.co/keremberke/yolov8m-forklift-detection/blob/6ec7a4f19deca016c4f6f5d87b8e90b98b5ec415/best.pt)

CPU NMS 使用置信度下限 0.001、IoU 0.7，每图最多保留 300 个候选。统一 `detection/evaluate.py` 采用 COCO bbox 口径，`maxDets=[1,10,100]`。首图预热 20 次，前向计时包含检测头解码，排除读图、预处理、传输、NMS、写盘和评分。前 5 张图的 CPU/MUSA 预测已逐类核对，见 `result/runtime_validation.json`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/keremberke-yolov8m-forklift-detection'
run="$model/result/forklift_valid_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 5` 可验证入口。默认数据为 `dataset/forklift-object-detection/valid/`，运行环境已登记为 `ultralytics-8.0.21`。 [依赖清单](../../environment/ultralytics-8.0.21.txt)

本次产物位于 `result/forklift_valid_20261204T020255_270881629Z/`，包含结果摘要、原图像素 `xywh` 预测、逐图计时、标准评分 JSON 和 `delivery_audit.json`。
