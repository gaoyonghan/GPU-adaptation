# keremberke/yolov8m-plane-detection 的 S5000 原始验证集结果

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8m-plane-detection/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8m-plane-detection' "$GPU" smoke
```

S5000 GPU 4 使用原始 YOLOv8m 权重完成 **Overhead Plane Detector v4（raw images）/ valid** 全部 50 张图推理。45 个飞机标注和 5 张无标注图均参与统一评分。

| 指标 | 结果 |
|---|---:|
| AP | 75.182841% |
| AP50 | 100.000000% |
| 平均纯前向耗时 | 16.477997 ms/张 |

使用 Ultralytics 8.0.21，FP32、640×640 LetterBox、batch 1、TF32 关闭。首图预热 20 次，逐图同步计时。评分采用项目统一 COCO bbox 口径，maxDets=100。

数据来源、标注及许可见 [DATASETS.md](DATASETS.md)。模型与结果桶为 `s3://shenligong/model inference for GPU adaptation/detection/ludongxiao/models/keremberke-yolov8m-plane-detection/`。

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
MUSA_VISIBLE_DEVICES=4 python3 'detection/ludongxiao/models/keremberke-yolov8m-plane-detection/inference_original.py'
```

将推理输出的目录传给项目的 `detection/evaluate.py --run-dir <结果目录>` 计算 AP 和 AP50。
