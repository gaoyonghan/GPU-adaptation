# YOLOv5m 垃圾检测在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov5m-garbage/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov5m-garbage' "$GPU" smoke
```

使用作者发布的 `best.pt`，修订为 `ebdca4f80c13540fdea1638417ebd3ec0949fcf7`，SHA-256 为 `71a36a694d43b7a918db9387e3abbc6e662220ec6699b94b7da739aa1c26c75c`。权重中的 `yolov5.models` 类名映射到上游 YOLOv5 v7.0 实现 `915bbf294bb74c859f0b41f1c23bc395014ea679`。 [原始权重](https://huggingface.co/keremberke/yolov5m-garbage/blob/ebdca4f80c13540fdea1638417ebd3ec0949fcf7/best.pt) · [上游源码](https://github.com/ultralytics/yolov5/tree/915bbf294bb74c859f0b41f1c23bc395014ea679)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 23.849097% | 39.972448% | 9.707946 ms/张 |

评测使用完整 `valid` 划分，覆盖 2,098 张 416×416 图像、18,916 个标注框和六个类别。模型按类别名称对应源标注的类别 ID。转换 COCO 标注时只将标注记录 ID 加 1，原图像素坐标沿用发布值。 [固定版本数据集](https://huggingface.co/datasets/keremberke/garbage-object-detection/tree/d8ad1490da2686d7af5c6a7f3d8844f0f9542b0f)

输入使用 640×640 LetterBox。MUSA FP32、batch=1、关闭 TF32，首图预热 20 次。逐图同步计时包含检测头解码，排除读图、预处理、传输、CPU NMS 和评分。按类别执行多标签 NMS，置信度下限 0.001、IoU 0.65、每图最多保留 300 框。项目的 `detection/evaluate.py` 按 COCO bbox 口径评分，`maxDets=[1,10,100]`。CPU 与 MUSA 在前 5 张图上匹配了全部 1,257 个预测框，坐标分量最大绝对差为 0.001083 像素。上游 CPU NMS 共打印 14 次耗时提示，均发生在对应图像的输出写入之后。本次评测的每张图均有预测结果。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/keremberke-yolov5m-garbage'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 4 的 S5000 和已登记的 `yolov5-v7.0-cpuvision` 环境。将新运行目录作为脚本的首个参数后，可加 `--limit 5` 或 `--device cpu`。服务器的原始验证集位于 `dataset/garbage-object-detection/valid/`。

[结果摘要](result/garbage_valid_20261204T094503_117279117Z/summary.txt) · [评分 JSON](result/garbage_valid_20261204T094503_117279117Z/standardized_detection/metrics.json) · [交付核验](result/garbage_valid_20261204T094503_117279117Z/delivery_audit.json)
