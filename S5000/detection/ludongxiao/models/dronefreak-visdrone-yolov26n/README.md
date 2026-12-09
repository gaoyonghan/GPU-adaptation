# dronefreak/visdrone-yolov26n 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/dronefreak-visdrone-yolov26n/weights/`。

```bash
bash detection/run-s5000.sh 'dronefreak-visdrone-yolov26n' "$GPU" smoke
```

使用发布者原始 `best.pt` 和 **VisDrone2019-DET `val` 全部 548 张图、38,759 个计分框**。评测复用此前 dronefreak YOLOv8s 使用的共享数据 `dataset/visdrone2019-det-val-dronefreak/` 及作者 YOLO 转换生成的 COCO 标注。模型输出 11 类，`others` 的标注数为 0，整体 AP 对有标注的 10 类求平均。 [上游模型](https://huggingface.co/dronefreak/visdrone-yolov26n) · [数据与类别说明](../../../../dataset/visdrone2019-det-val-dronefreak/README.md)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 29.253715% | 48.090224% | 7.570569 ms/张 |

权重来自修订 `c6b85f252207a28a03f568b4c744ffcb52866bf8`，SHA-256 为 `22bce564cd5ea10b21ba81b33c71230ad1c99a7a89718e1d5f902004b6264f1f`。权重记录的 Ultralytics 版本为 8.4.155，本次复用同版本环境。权重的检测头配置为 `end2end=False`，按发布参数使用 1280×1280 的 LetterBox 输入及 500 个候选上限。 [固定版本权重](https://huggingface.co/dronefreak/visdrone-yolov26n/blob/c6b85f252207a28a03f568b4c744ffcb52866bf8/best.pt)

模型在 S5000 上使用 MUSA FP32、batch=1、关闭 TF32。CPU 执行原版按类别多标签 NMS，置信度下限 0.001、NMS IoU 0.7、每图至多 500 个框。项目 `detection/evaluate.py` 使用统一 COCO bbox `maxDets=[1,10,100]` 协议。首图预热 20 次，平均同步前向耗时包含检测头解码，排除读图、预处理、数据传输、NMS、坐标还原及评分。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/dronefreak-visdrone-yolov26n'
run="$model/result/visdrone2019_det_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 5` 可验证入口。默认读取共享数据目录的 `source/images/` 和 `annotations/instances_val.json`。推理环境已登记为 `ultralytics-8.4.155-cpuvision`。 [依赖清单](../../environment/ultralytics-8.4.155-cpuvision.txt)

本次产物位于 `result/visdrone2019_det_val_20261204T021844_886812351Z/`，包含结果摘要、原图像素 `xywh` 预测、逐图计时、标准评分 JSON 和 `delivery_audit.json`。

`result/runtime_validation.json` 记录了前 5 张图的 CPU 和 MUSA 对照。2,500 个检测框的类别数量一致，坐标最大绝对差为 0.00055 像素，置信度最大绝对差为 0.00000343。
