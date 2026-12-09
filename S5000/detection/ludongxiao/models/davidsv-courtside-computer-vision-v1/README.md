# Davidsv/CourtSide-Computer-Vision-v1：S5000 原始来源验证集评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/davidsv-courtside-computer-vision-v1/weights/`。

```bash
bash detection/run-s5000.sh 'davidsv-courtside-computer-vision-v1' "$GPU" smoke
```

已完成 **tennis-court-keypoints v1 / valid 全部60张、474个GT、8类** 的真实S5000推理和统一检测评分。

| 指标 | 结果 |
|---|---:|
| AP（IoU0.50:0.95） | 99.484782% |
| AP50 | 99.597772% |
| 平均纯前向耗时 | 6.004996 ms/张 |
| 累计纯前向 | 0.360299732536 秒 |

数据来源、版本、类别、原始划分、标签转换、许可与存储位置见 [DATASETS.md](DATASETS.md)。这是模型作者引用的原始球场数据源的八类结果；racket、tennis_ball无GT，不能报告十类mAP。作者合并训练集的精确版本及划分未公开。

## 执行与核验

2026-11-27在MTT S5000物理GPU4运行。原始YOLO11n十类权重不变，SHA256 `be98152dc5ddcf5552d2b71ae6480d2c6bcf360a1f2369e21b4dc66da442dfcb`；固定Ultralytics8.3.228隔离环境，FP32、batch1、640×640、TF32关闭。沿用原生LetterBox及Conv+BN推理融合。
先对十类执行原生class-aware NMS（conf0.001、IoU0.7、max_det300、multi_label=True），再取本验证集标注的8类，无额外NMS。

前3张真实源验证图的CPU/MUSA原始输出通过既定误差门槛，见 `runtime_validation.json`；这不代表bit-exact或完整60张CPU/MUSA AP一致。首张预热20次不计时，逐图同步GPU计纯前向，排除读图、预处理、传输、CPU NMS及保存。
60张完整覆盖、474个GT转换、584条预测、逐图时长精确求和、原始源文件哈希及未修改统一评分器均通过审计。标准COCOeval bbox评分使用IoU0.50～0.95、101 recall点、maxDets=[1,10,100]，数据不是COCO2017。

## 文件与位置

- 本次结果：`result/original_sources_20261127T055352_006732Z/tennis-court-keypoints-v1_valid/`
- S5000模型：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/davidsv-courtside-computer-vision-v1`
- S5000数据：`/home/ecs-user/model inference for GPU adaptation/dataset/courtside-original-sources`
- 桶内模型/结果：`s3://shenligong/model inference for GPU adaptation/detection/ludongxiao/models/davidsv-courtside-computer-vision-v1/`
- 桶内数据：`s3://shenligong/model inference for GPU adaptation/dataset/courtside-original-sources/`

新结果目录保存 `run.json`、`model_info.json`、`runtime_validation.json`、`forward_timings.csv`、`predictions.json`、`standardized_detection/`、`evaluation_summary.json`、`delivery_audit.json`、数据说明及源码快照。`latest_original_run.json`与`latest_run.json`指向本次已完成任务。
历史COCO2017二类跨域评测保留于原结果目录，说明见 [README_COCO2017_HISTORY.md](README_COCO2017_HISTORY.md)。

## 复现

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/davidsv-courtside-computer-vision-v1'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference_original.py" --splits valid
```

默认使用已校验的原始来源验证集，不下载数据、不训练模型；评测结束后再执行同目录的审计/交付脚本。
