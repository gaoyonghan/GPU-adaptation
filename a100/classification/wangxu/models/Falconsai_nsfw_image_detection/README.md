# Falconsai/nsfw_image_detection

## A100 运行

按[共享环境说明](../../environment/README.md)激活 `wangxu-a100`，
从仓库根目录执行以下命令。设备默认 `cuda:0`。

```bash
model='classification/wangxu/models/Falconsai_nsfw_image_detection'
run="$PWD/$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -u -B "$model/inference.py" --output-dir "$run" &&
python -u -B classification/evaluate.py --run-dir "$run"
```

使用 FP32、eager、batch 32、4 个 DataLoader workers、CPU intra-op/inter-op 各 1、1 批预热。
AMP 和 TF32 均关闭。计时区间为输入传输后、前向开始前同步 CUDA 到前向结束后再次同步 CUDA。

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261128_111826_737215`](result/full_a100_20261128_111826_737215/)
- 评测范围：11,000 张图片。
- [运行摘要](result/full_a100_20261128_111826_737215/summary.json) · [评分结果](result/full_a100_20261128_111826_737215/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重和数据

[模型仓库](https://huggingface.co/Falconsai/nsfw_image_detection)，revision `96cb0d0342c7afb80cab76ecc58b265fa44da256`。
`weights/` 包含权重、配置和 SHA-256 清单。
预处理采用官方 ViT 图像处理器，输入为 224×224 RGB。

[数据集](https://huggingface.co/datasets/SamoXXX/MV-VDB-photos-small)，revision `1613c1bc51ea769c91ebc13dfa276377c4f513f3`。
使用 `dataset/MV-VDB-photos-small` 中的 11,000 张图片。
模型输出 → 公共评分类别：0 normal → 0 sfw, 1 nsfw → 1 nsfw。

## 输出

每次运行在 `result/<run-id>/` 保存 `summary.json`、运行日志、样本清单、逐图预测和标准分类评分包。
公共评分器将指标写入 `standardized_classification/metrics.json`。
报告指标为Accuracy（Top-1）、NSFW 类 Precision、NSFW 类 Recall 和平均前向耗时。

## 已知限制

- SFW/NSFW 为 10:1，两类的图片来源有差异。数据卡列出的许可证为 unknown。
