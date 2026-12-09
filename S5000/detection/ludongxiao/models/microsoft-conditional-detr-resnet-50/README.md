# microsoft/conditional-detr-resnet-50

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/microsoft-conditional-detr-resnet-50/weights/`。

```bash
bash detection/run-s5000.sh 'microsoft-conditional-detr-resnet-50' "$GPU" smoke
```

[官方模型与权重](https://huggingface.co/microsoft/conditional-detr-resnet-50/tree/8f8795fb7c319c7862d4f4cd699e76bb09cf2593)使用 ResNet-50 主干、300 个查询和 COCO2017 的 80 个有效类别。权重及官方配置的校验值保存在 weights/，可在该目录用 sha256sum -c model_files.sha256 复核。

[推理环境](../../environment/transformers-4.51.3-timm-cpuvision.txt)使用 Transformers 4.51.3 和 timm 1.0.15。图像按官方配置等比例缩放，短边目标 800 像素，长边上限 1,333 像素。S5000 前向使用 MUSA FP32 和 eager attention。CPU 后处理沿用原作者的 sigmoid 前 100 个候选并保留有效 COCO 类别。推理使用保存的冻结批归一化参数和统计量。

## 运行

在 S5000 项目根目录运行。项目默认使用共享 dataset/coco2017/val2017。

```bash
model='detection/ludongxiao/models/microsoft-conditional-detr-resnet-50'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## COCO2017 全量评测

北京时间 2026-11-17 16:17:18 完成。使用 COCO2017 val2017 的全部 5,000 张图片和官方标注，评分采用项目统一 COCO bbox 协议。单张推理，预热 20 次。平均前向时间使用 GPU 同步计时。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 40.928658% | 61.867780% | 29.924373 |

[完整运行](result/coco2017_val_20261117T081140_692085856Z/)包含[评分 JSON](result/coco2017_val_20261117T081140_692085856Z/standardized_detection/metrics.json)、预测文件及[逐图计时](result/coco2017_val_20261117T081140_692085856Z/forward_timings.csv)。
