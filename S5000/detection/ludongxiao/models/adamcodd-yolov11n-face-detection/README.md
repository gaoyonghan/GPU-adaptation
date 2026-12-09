# AdamCodd YOLO11n 人脸检测在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/adamcodd-yolov11n-face-detection/weights/`。

```bash
bash detection/run-s5000.sh 'adamcodd-yolov11n-face-detection' "$GPU" smoke
```

使用作者发布的 `model.pt`，修订为 `0e97fea5eacb1460b35725c929d813c7095841b5`，SHA-256 为 `f5b3aaa834fd0acde177a0e84577458baa079d1ae5e9f500a9d03ca7d3a54c81`。推理使用权重记录的 Ultralytics 8.3.61。 [原始权重](https://huggingface.co/AdamCodd/YOLOv11n-face-detection/blob/0e97fea5eacb1460b35725c929d813c7095841b5/model.pt)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 34.021530% | 59.732976% | 6.034149 ms/张 |

复用 `dataset/wider_face/val/` 的完整 3,226 张原图和共享 COCO 标注。标注含 39,112 个有效人脸框与 585 个 crowd 忽略框。模型的 `face` 类别 0 映射到标注类别 1。复核了所有原图的 SHA-256 和评分标注校验值。 [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html)

输入使用 640×640 LetterBox，MUSA FP32、batch=1、关闭 TF32，首图预热 20 次。逐图同步计时包含检测头解码，排除读图、预处理、数据传输、CPU NMS、坐标还原和评分。NMS 置信度下限 0.001、IoU 0.7、最多保留 300 框。AP 和 AP50 由项目 `detection/evaluate.py` 按统一 COCO bbox 口径计算，`maxDets=[1,10,100]`。

前 5 张图的 CPU 与 MUSA 输出匹配了全部 1,024 个预测框，`xywh` 坐标分量最大绝对差为 0.000244 像素。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/adamcodd-yolov11n-face-detection'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 4 的 S5000。传入新运行目录后，可加 `--limit 5` 或 `--device cpu`。环境登记为 `ultralytics-8.3.61-cpuvision`，复用已有的 MUSA 与 CPU torchvision 依赖。固定版本的 Ultralytics wheel 保存在 `sources/`。

[结果摘要](result/wider_face_val_20261204T103011_396848021Z/summary.txt) · [评分 JSON](result/wider_face_val_20261204T103011_396848021Z/standardized_detection/metrics.json) · [交付核验](result/wider_face_val_20261204T103011_396848021Z/delivery_audit.json)
