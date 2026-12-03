# 本次使用的数据集：tennis-court-keypoints v1 / valid

2026-11-27，按用户“优先原模型数据集、只需要一个验证集”的要求，本次只使用作者引用的球场数据源。

| 项目 | 本次实际取值 |
|---|---|
| 发布者 | TennisCV / tenniscv-yywpa |
| 原始项目与固定版本 | tennis-court-keypoints / 1 |
| 版本生成时间 | 2024-03-05 |
| 数据来源 | [https://universe.roboflow.com/tenniscv-yywpa/tennis-court-keypoints/dataset/1](https://universe.roboflow.com/tenniscv-yywpa/tennis-court-keypoints/dataset/1) |
| 实际评测划分 | 原始 valid，完整 60 张 |
| GT 数量 | 474 个目标，8 类；没有空标注图片 |
| 原始版本划分 | train=209、valid=60、test=30，共299张；只评测valid |
| 原始许可 | CC BY 4.0，保留原始 README 与引用 |
| 原始导出包 | archive.zip，16,185,745字节 |
| 导出包 SHA256 | 7debbdecb82291bbccd749fb0673c6a53534fbb24aa241fc93b0eef105ba574c |
| 图片目录 | tennis-court-keypoints-v1/source/valid/images/ |
| 原始标签 | tennis-court-keypoints-v1/source/valid/labels/ |
| 评分标注 | tennis-court-keypoints-v1/annotations/instances_valid.json |
| 标注 SHA256 | 3a13fcb152d5b466e30f3bdc0a18405d17da1cf5dbab76350090564bf4dfbc97 |
| S5000 数据根目录 | `/home/ecs-user/model inference for GPU adaptation/dataset/courtside-original-sources` |
| 存储桶对应目录 | `s3://shenligong/model inference for GPU adaptation/dataset/courtside-original-sources/` |

模型作者的固定版本[模型卡](https://huggingface.co/Davidsv/CourtSide-Computer-Vision-v1/blob/2c66f41b89ec4614f652f52c1c9593d0c00a5fad/README.md)列出三个训练来源：

1. [Viren Dhanwani / tennis-ball-detection](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection)：网球。本次未下载、未评测。
2. [Tesi / dataset1-yx5qr](https://universe.roboflow.com/tesi-mpvmr/dataset1-yx5qr)：球拍及球。本次未下载、未评测。
3. [TennisCV / tennis-court-keypoints](https://universe.roboflow.com/tenniscv-yywpa/tennis-court-keypoints/dataset/1)：球场区域与网。本次使用v1的valid。

作者未发布最终合并训练集的文件、精确版本清单和样本划分。checkpoint仅记录训练路径 `training/dataset_combined/data.yaml`。
因此，本次可确认是作者引用的原始来源项目的v1验证集，不能声称完全复现作者的合并十类验证集。未使用COCO2017兜底。

## 类别与标签转换

原始导出是YOLO多边形标签。每个原始多边形按全部顶点的最小/最大x、y生成轴对齐检测框，转换到像素COCO xywh；不裁剪、不筛图、不增删标注。保留原始标签行号和多边形，检测面积使用框面积。
474个框全部与当前固定Ultralytics 8.3.228的 `segments2boxes` 核对通过（最大像素差3.71044922e-05）。

| 原始标签ID | 模型ID | 评分category_id | 名称 | GT框数 |
|---:|---:|---:|---|---:|
|0|2|3|bottom-dead-zone|59|
|1|3|4|court|60|
|2|4|5|left-doubles-alley|59|
|3|5|6|left-service-box|59|
|4|6|7|net|60|
|5|7|8|right-doubles-alley|59|
|6|8|9|right-service-box|59|
|7|9|10|top-dead-zone|59|

本次8类以外的racket、tennis_ball仍参与模型十类NMS，之后排除评分，因为本验证集没有这两类GT。不能把本次结果标作十类mAP。

源版本valid与train之间的完全相同文件和解码后RGB图片匹配数均为0；完整重复组见 `delivery_audit.json`。这不证明与作者未公开的最终训练集无重叠，也不衡量独立新场景的泛化。
`dataset_manifest.json`和各源目录manifest记录逐文件SHA256。原包及原始三个划分保留用于溯源，本次只对valid推理和评分。
