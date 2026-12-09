# ENOT-AutoDL/yolov8s_visdrone 的 S5000 原始验证集结果

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/enot-autodl-yolov8s-visdrone/weights/`。

```bash
bash detection/run-s5000.sh 'enot-autodl-yolov8s-visdrone' "$GPU" smoke
```

在 S5000 GPU4 使用 ENOT x2 权重完成 VisDrone2019-DET / val 全部 548 张图推理。数据集包含 38,759 个计分框，覆盖模型的全部 10 类。

| 指标 | 结果 |
|---|---:|
| AP | 27.869998% |
| AP50 | 45.895099% |
| 平均纯前向耗时 | 7.815863 ms/张 |

输入为 928×928 LetterBox，FP32、batch=1、TF32 关闭。首图预热 20 次，逐图同步计时，计时涵盖前向与 Detect 解码。原生 CPU NMS 使用 conf=0.001、IoU=0.7、max_det=300。统一 COCO bbox 评分使用 maxDets=100。

数据集和转换方式见 [DATASETS.md](DATASETS.md)。数据桶为 `s3://shenligong/model inference for GPU adaptation/dataset/visdrone2019-det-val-enot/`，模型与结果桶为 `s3://shenligong/model inference for GPU adaptation/detection/ludongxiao/models/enot-autodl-yolov8s-visdrone/`。

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/enot-autodl-yolov8s-visdrone'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference_original.py"
```

推理打印本次结果目录。使用项目统一评分脚本 `detection/evaluate.py --run-dir <结果目录>` 计算 AP 和 AP50。
