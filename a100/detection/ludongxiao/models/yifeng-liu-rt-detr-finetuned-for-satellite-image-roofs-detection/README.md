# Yifeng-Liu/rt-detr-finetuned-for-satellite-image-roofs-detection

历史 A100 记录覆盖 1,934 张图，使用 `cuda:0`，推理和 bbox AP 评测均完成。

## 准备环境和输入

按照[环境说明](../../environment/README.md)创建并激活 `yifeng-liu-rt-detr-finetuned-for-satellite-image-roofs-detection`。在仓库的 `a100/` 目录执行，`A100_ARTIFACTS` 指向有权限读取的制品根目录。

从对象存储的 `dataset/satellite-building-segmentation/` 保留原有目录结构复制到 `$A100_DATASET_ROOT/satellite-building-segmentation/`。

```bash
model=detection/ludongxiao/models/yifeng-liu-rt-detr-finetuned-for-satellite-image-roofs-detection
artifacts="$A100_ARTIFACTS/$model"
export A100_DATASET_ROOT="${A100_DATASET_ROOT:-$PWD/dataset}"
mkdir -p "$model/weights" "$A100_DATASET_ROOT"
cp -R -- "$artifacts/weights/." "$model/weights/"
mkdir -p "$A100_DATASET_ROOT/satellite-building-segmentation"
cp -R -- "$A100_ARTIFACTS/dataset/satellite-building-segmentation/." "$A100_DATASET_ROOT/satellite-building-segmentation/"
```

## 推理和评测

```bash
export CUDA_VISIBLE_DEVICES=0
python "$model/inference.py" --limit 3 --warmup 1 --output-dir "$model/result/smoke_001"
python "$model/inference.py" --output-dir "$model/result/run_001"
python detection/evaluate.py --run-dir "$PWD/$model/result/run_001"
```

全量推理生成 `inference_output.json`、`run.json`、预测和计时文件。标准 COCO 评分输入随结果生成，评测后在运行目录生成 `evaluation_summary.json`。重复运行时用新的结果目录。

`--output-dir` 必须位于本模型的 `result/` 目录。模型目录中可直接运行 `python inference.py`，默认共享数据路径以文件位置解析，默认输出为带时间戳的运行目录。

历史归档位于 `$artifacts/result/a100_satellite_building_val_20261128T031113_305235001Z_2467/`。其中的全量结果对应历史执行版本，本目录的 GitHub 入口仍待在 A100 上从新环境复测。
