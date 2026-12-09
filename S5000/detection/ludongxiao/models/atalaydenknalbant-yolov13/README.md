# atalaydenknalbant/Yolov13 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/atalaydenknalbant-yolov13/weights/`。

```bash
bash detection/run-s5000.sh 'atalaydenknalbant-yolov13' "$GPU" smoke
```

按项目记录使用 `yolov13n.pt` 和 iMoonLab 的 YOLOv13 上游分支。 [权重](https://huggingface.co/atalaydenknalbant/Yolov13/blob/993779298f08c7bbb896eb82abd45fc3d8f94f61/yolov13n.pt) · [YOLOv13 源码](https://github.com/iMoonLab/yolov13)

评测使用 **Microsoft COCO 2017 Object Detection 验证集（val2017）** 全部 5,000 张图、80 类，按 COCO bbox 评分。

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 40.490979% | 56.471536% | 11.640569 ms/张 |

输入使用 Ultralytics 原生等比例缩放和步长对齐，标称尺寸 640。采用 MUSA FP32、batch=1，预热 20 次后逐图同步计量模型前向。CPU 上使用原生 NMS。

```bash
cd '/mnt/data/model inference for GPU adaptation'
MUSA_VISIBLE_DEVICES=4 bash detection/ludongxiao/models/atalaydenknalbant-yolov13/run_validation.sh
```

[评分明细](result/coco2017_val_20261206T011943_438478678Z/standardized_detection/metrics.json) · [逐图计时](result/coco2017_val_20261206T011943_438478678Z/forward_timings.csv)
