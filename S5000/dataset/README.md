# S5000 共享数据集

将 `S5000_DATASET_ROOT` 设为共享数据根目录。默认使用 `$S5000_ASSET_ROOT/dataset`。

- 目标检测的[模型索引](../detection/README.md#模型索引与所用数据集)列出每个模型的验证划分及数据位置。COCO 2017 验证集位于 `coco2017/val2017/`，边界框标注位于 `coco2017/annotations/instances_val2017.json`。
- 图像特征提取的[数据包索引](../image-feature-extraction/ludongxiao/environment/model_environment.csv)中，`bundle` 列记录共享数据根目录下的相对路径。A100 和 S5000 比较时使用同一份原图及样本清单。
