# PekingU/rtdetr_v2_r101vd

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/pekingu-rtdetr-v2-r101vd/weights/`。

```bash
bash detection/run-s5000.sh 'pekingu-rtdetr-v2-r101vd' "$GPU" smoke
```

[官方模型与权重](https://huggingface.co/PekingU/rtdetr_v2_r101vd/tree/2c5dbbd2d4d8c8814827a3b42737ba1afce3cf2a)使用 ResNet-101vd 主干、6 层解码器、640 × 640 输入和 300 个查询，输出 COCO2017 的 80 个检测类别。模型权重、配置及图像预处理配置的校验值保存在 weights/。在该目录内运行 sha256sum -c model_files.sha256 可复核。

[推理环境](../../environment/transformers-4.51.3-cpuvision.txt)使用 Transformers 4.51.3。CPU 执行官方图像预处理和后处理，S5000 上使用 MUSA FP32、eager attention 和 PyTorch 可变形注意力实现。使用官方 RGB 图像缩放和 1/255 重标定。后处理使用 focal-loss 分数取前 300 个候选，保留 COCO 类别映射。

## 运行

在 S5000 项目根目录运行。项目默认使用共享 dataset/coco2017/val2017。

```bash
model='detection/ludongxiao/models/pekingu-rtdetr-v2-r101vd'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## COCO2017 全量评测

北京时间 2026-11-17 11:00:59 完成。使用 COCO2017 val2017 的全部 5,000 张图片和官方标注，评分采用项目统一 COCO bbox 协议。单张推理，预热 20 次。平均前向时间由 GPU 同步计时得到，涵盖模型前向。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 54.319695% | 72.786081% | 36.207355 |

[完整运行](result/coco2017_val_20261117T025513_669306203Z/)包含[评分 JSON](result/coco2017_val_20261117T025513_669306203Z/standardized_detection/metrics.json)、预测文件及[逐图计时](result/coco2017_val_20261117T025513_669306203Z/forward_timings.csv)。
