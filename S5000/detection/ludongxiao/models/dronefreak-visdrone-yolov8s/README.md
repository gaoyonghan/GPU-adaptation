# dronefreak/visdrone-yolov8s：S5000原始VisDrone验证集重跑

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/dronefreak-visdrone-yolov8s/weights/`。

```bash
bash detection/run-s5000.sh 'dronefreak-visdrone-yolov8s' "$GPU" smoke
```

已完成 **VisDrone2019-DET / val，完整548张、38,759个计分GT** 的真实推理和统一评分。

| 指标 | 结果 |
|---|---:|
| AP（IoU0.50:0.95） | 33.706798% |
| AP50 | 54.408080% |
| 平均纯前向耗时 | 11.803409 ms/张 |
| 累计纯前向 | 6.468268 秒 |

数据准确名称、来源版本、11类映射、忽略标注转换及桶路径见 [DATASETS.md](DATASETS.md)。模型保留11类输出，10类有GT，others无GT；整体AP平均有GT类别。本次使用作者YOLO转换后的val标注和统一COCO bbox maxDets100协议，非官方VisDrone挑战赛实现；作者模型卡则报告test结果。

## 模型与核验

2026-11-27，在MTT S5000物理GPU4执行。原始best.pt保持不变：SHA256 `29dae68ac5028cedac1f396333ac89cd9c74232691155243d70d9a1c16cdb24e`，HF revision `1aca1d6caa332a2f0f797bb1cdbf8b9aa9af9a9e`。
固定Ultralytics8.4.155，原始11类YOLOv8s，CPU FP32 Conv+BN推理融合后移入MUSA；FP32、batch1、1280×1280、TF32关闭。原生LetterBox及全11类class-aware NMS，conf0.001、IoU0.7、max_det500、multi_label=True，未额外执行NMS或COCO类别投影。
前3张本数据集真实图片的CPU/MUSA原始输出对照通过：框atol0.05/rtol1e-4、分数atol1e-4/rtol1e-3；不声称548张完整CPU/MUSA AP一致。
首张预热20次不计时，逐图前后同步MUSA计纯前向，含原生模型及Detect/DFL解码，排除读图、预处理、设备传输、CPU NMS、评分及保存。548个时长求和核对通过。
548图、全部38759个有效GT及1410条排除行的转换/来源核验、原始文件哈希、预测哈希与完整评分均通过审计。统一评分脚本SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`，保持不变。

## 位置

- S5000结果：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/dronefreak-visdrone-yolov8s/result/original_visdrone_20261127T074011_214309Z/visdrone2019-det-val-dronefreak_val`
- 数据目录：`/home/ecs-user/model inference for GPU adaptation/dataset/visdrone2019-det-val-dronefreak`
- 桶内模型及结果：`s3://shenligong/model inference for GPU adaptation/detection/ludongxiao/models/dronefreak-visdrone-yolov8s/`
- 桶内数据：`s3://shenligong/model inference for GPU adaptation/dataset/visdrone2019-det-val-dronefreak/`

历史COCO2017三类结果保留，见 [README_COCO2017_HISTORY.md](README_COCO2017_HISTORY.md)。

## 复现

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/dronefreak-visdrone-yolov8s'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference_original.py" --splits val
```
