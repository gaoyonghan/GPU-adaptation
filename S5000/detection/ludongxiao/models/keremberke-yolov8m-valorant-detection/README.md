# YOLOv8m Valorant 检测在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8m-valorant-detection/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8m-valorant-detection' "$GPU" smoke
```

使用作者发布的 `best.pt`，修订为 `faa21c418349d4690a7eb5daa7223371b0fdb298`，SHA-256 为 `db5a2751fdaaac7ef67f80e2642daeead57fbf19a8e0168825b1a8e90927bee9`。推理沿用权重记录的 Ultralytics 8.0.21。 [原始权重](https://huggingface.co/keremberke/yolov8m-valorant-detection/blob/faa21c418349d4690a7eb5daa7223371b0fdb298/best.pt)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 60.396218% | 96.264330% | 16.356105 ms/张 |

使用发布者的完整 `valid` 划分，覆盖 1,983 张 416×416 游戏画面和 2,072 个标注框。四个类别按名称对应源标注的类别 ID。已逐张核对 JPEG 与源归档字节。COCO 转换仅将标注记录 ID 加 1，保留原图、类别 ID 和框坐标。 [固定版本数据集](https://huggingface.co/datasets/keremberke/valorant-object-detection/tree/8e08ea0dda44a5c942164865f3c2fc10f0e476ab)

输入使用 640×640 LetterBox。MUSA FP32、batch=1、关闭 TF32，首图预热 20 次。逐图同步计时包含检测头解码，排除读图、预处理、传输、CPU NMS 和评分。按类别执行多标签 NMS，置信度下限 0.001、IoU 0.7、每图最多保留 300 框。项目的 `detection/evaluate.py` 按统一 COCO bbox 口径评分，`maxDets=[1,10,100]`。前 5 张图的 CPU 和 MUSA 输出匹配了全部 60 个预测框，坐标分量最大绝对差为 0.000198 像素。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/keremberke-yolov8m-valorant-detection'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 4 的 S5000 和已登记的 `ultralytics-8.0.21` 环境。将新运行目录作为首个参数后，可加 `--limit 5` 或 `--device cpu`。

[结果摘要](result/valorant_valid_20261204T093352_563672688Z/summary.txt) · [评分 JSON](result/valorant_valid_20261204T093352_563672688Z/standardized_detection/metrics.json) · [交付核验](result/valorant_valid_20261204T093352_563672688Z/delivery_audit.json)
