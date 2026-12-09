# Yifeng-Liu/rt-detr-finetuned-for-satellite-image-roofs-detection

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/yifeng-liu-rt-detr-finetuned-for-satellite-image-roofs-detection/weights/`。

```bash
bash detection/run-s5000.sh 'yifeng-liu-rt-detr-finetuned-for-satellite-image-roofs-detection' "$GPU" smoke
```

卫星屋顶检测模型，架构为 RT-DETR R101vd。原始权重和处理器来自 [Hugging Face 固定提交](https://huggingface.co/Yifeng-Liu/rt-detr-finetuned-for-satellite-image-roofs-detection/tree/02460f22753964df59938b5dff5176790403658f)。在 `weights/` 下运行 `sha256sum -c model_files.sha256` 可复核文件。

模型输出索引 0，按作者使用的标注映射到 `building` 类。与 PekingU RT-DETR 共用已有的 [Transformers 4.51.3 环境](../../environment/transformers-4.51.3-cpuvision.txt)。使用已发布处理器，RGB 输入缩放至 640 × 640，MUSA 执行 FP32 前向。AP 评测保留原生最高分的 300 个候选框，置信阈值设为 0。

## 运行

默认使用共享 COCO2017 验证图。计算建筑检测 AP 时，从项目根目录选择[卫星建筑验证集](../../../../dataset/satellite-building-segmentation/README.md)。这是作者使用的数据集的公开 validation 划分，含 1,934 张图和 26,132 个原始标注。

```bash
model='detection/ludongxiao/models/yifeng-liu-rt-detr-finetuned-for-satellite-image-roofs-detection'
run="$model/result/satellite_building_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --dataset dataset/satellite-building-segmentation --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## 卫星建筑全量评测

北京时间 2026-11-17 09:39:14 完成，与上面的验证集划分对应。预测、计时和评分见[本次运行目录](result/satellite_building_val_20261117T013654_981273077Z/)。计时在每张图的模型调用前后同步，预热 20 次。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 46.951439% | 71.359252% | 35.305160 |

另有[COCO2017 推理记录](result/coco2017_val_20261117T013654_981273077Z/)，覆盖 5,000 张图。COCO2017 官方类别缺少 building，因此该运行仅记录预测和计时。
