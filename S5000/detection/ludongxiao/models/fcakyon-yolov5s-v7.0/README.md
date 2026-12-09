# fcakyon/yolov5s-v7.0

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/fcakyon-yolov5s-v7.0/weights/`。

```bash
bash detection/run-s5000.sh 'fcakyon-yolov5s-v7.0' "$GPU" smoke
```

模型使用 COCO2017 的 80 个类别。权重版本和校验值保存在 weights/，可在该目录用 sha256sum -c model_files.sha256 复核。[Hugging Face 权重](https://huggingface.co/fcakyon/yolov5s-v7.0/tree/eea3e6b861376799e180a08733bc6064998ad767)

输入使用验证集的等比例缩放，填充到 640×640。前向使用 S5000 MUSA FP32，后处理使用 YOLOv5 v7.0 的 CPU 多标签分类 NMS，置信阈值 0.001，NMS IoU 阈值 0.65，每图最多保留 300 个候选。统一 COCO 评分使用 maxDets=100。[YOLOv5 v7.0 源码](https://github.com/ultralytics/yolov5/tree/915bbf294bb74c859f0b41f1c23bc395014ea679)

环境文件记录了 MUSA PyTorch 和 CPU TorchVision 的版本。[推理环境](../../environment/yolov5-v7.0-cpuvision.txt)

## 运行

在 S5000 项目根目录运行。项目默认使用共享 dataset/coco2017/val2017。

```bash
model='detection/ludongxiao/models/fcakyon-yolov5s-v7.0'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## COCO2017 全量评测

北京时间 2026-11-17 16:27:30 完成。使用 COCO2017 val2017 的全部 5,000 张图片和官方标注，评分采用项目统一 COCO bbox 协议。单张推理，预热 20 次。平均前向时间使用 GPU 同步计时。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 37.442271% | 56.708154% | 5.072194 |

[完整运行](result/coco2017_val_20261117T082447_729981189Z/)包含[评分 JSON](result/coco2017_val_20261117T082447_729981189Z/standardized_detection/metrics.json)、预测文件及[逐图计时](result/coco2017_val_20261117T082447_729981189Z/forward_timings.csv)。
