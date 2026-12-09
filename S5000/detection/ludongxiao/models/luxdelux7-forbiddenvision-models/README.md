# ForbiddenVision 人脸检测在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/luxdelux7-forbiddenvision-models/weights/`。

```bash
bash detection/run-s5000.sh 'luxdelux7-forbiddenvision-models' "$GPU" smoke
```

使用 `luxdelux7/ForbiddenVision_Models` 发布的原始 YOLO11s 检测权重 `ForbiddenVision_face_detect_v1.pt`。权重固定到修订 `46f7c19f548abe403aef3794e4de7812b1bdfdae`，文件的 SHA-256 为 `0c28ef22bb5eaef86c4a1178439a0ddb36a7bc084b6812f6f437f4ad21e13968`。 [上游权重](https://huggingface.co/luxdelux7/ForbiddenVision_Models/blob/46f7c19f548abe403aef3794e4de7812b1bdfdae/ForbiddenVision_face_detect_v1.pt)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 16.511496% | 29.105161% | 9.394880 ms/张 |

数据源为共享的 `dataset/wider_face/val/`，覆盖 WIDER FACE `val` 全部 3,226 张原图。复用此前评测的 COCO 标注，39,112 个人脸正框和 585 个 crowd 忽略框。评分用统一 `detection/evaluate.py` 的 COCO bbox 协议和 `maxDets=[1,10,100]`。 [数据说明](../../../../dataset/wider_face/README.md) · [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html)

推理使用权重记录的 Ultralytics 8.3.183、640×640 LetterBox、batch=1、MUSA FP32，关闭 TF32。CPU 上的原版 Ultralytics NMS 使用置信度下限 0.001、IoU 0.7 和每图 300 框上限。首图预热 20 次。逐图同步前向耗时包括检测头解码，排除读图、预处理、张量传输、NMS、坐标还原、写盘及评分。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/luxdelux7-forbiddenvision-models'
run="$model/result/wider_face_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
    "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 5` 可验证入口。`--device cpu` 可运行 CPU 对照。 [依赖清单](../../environment/ultralytics-8.3.183-cpuvision.txt)

本次输出包含原图像素 `xywh` 预测、逐图计时、标准评分 JSON 和交付核验。前 5 张图的 CPU 与 MUSA 输出共匹配 111 个预测框，坐标分量最大绝对差为 0.000369 像素，置信度最大绝对差为 0.000001639。 [结果摘要](result/wider_face_val_20261204T025136_649874563Z/summary.txt) · [评分 JSON](result/wider_face_val_20261204T025136_649874563Z/standardized_detection/metrics.json) · [交付核验](result/wider_face_val_20261204T025136_649874563Z/delivery_audit.json)
