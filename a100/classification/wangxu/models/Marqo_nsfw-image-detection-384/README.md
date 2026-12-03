# Marqo/nsfw-image-detection-384

## A100 运行

按[共享环境说明](../../environment/README.md)激活 `wangxu-a100`，
从仓库根目录执行以下命令。设备默认 `cuda:0`。

```bash
model='classification/wangxu/models/Marqo_nsfw-image-detection-384'
run="$PWD/$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -u -B "$model/inference.py" --output-dir "$run" &&
python -u -B classification/evaluate.py --run-dir "$run"
```

使用 FP32、eager、batch 32、4 个 DataLoader workers、CPU intra-op/inter-op 各 1、1 批预热。
AMP 和 TF32 均关闭。计时区间为输入传输后、前向开始前同步 CUDA 到前向结束后再次同步 CUDA。

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261128_112051_192011`](result/full_a100_20261128_112051_192011/)
- 评测范围：11,000 张图片。
- [运行摘要](result/full_a100_20261128_112051_192011/summary.json) · [评分结果](result/full_a100_20261128_112051_192011/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重和数据

[模型仓库](https://huggingface.co/Marqo/nsfw-image-detection-384)，revision `0c26ec22111b83f106d72a55f611ec35962bcb65`。
`weights/` 包含权重、配置和 SHA-256 清单。
预处理采用官方 timm 配置，bicubic resize、center crop、mean/std 0.5，输入为 384×384 RGB。

[数据集](https://huggingface.co/datasets/SamoXXX/MV-VDB-photos-small)，revision `1613c1bc51ea769c91ebc13dfa276377c4f513f3`。
使用 `dataset/MV-VDB-photos-small` 中的 11,000 张图片。
模型输出 → 公共评分类别：0 NSFW → 1 nsfw, 1 SFW → 0 sfw。

## 输出

每次运行在 `result/<run-id>/` 保存 `summary.json`、运行日志、样本清单、逐图预测和标准分类评分包。
公共评分器将指标写入 `standardized_classification/metrics.json`。
报告指标为Accuracy（Top-1）、NSFW 类 Precision、NSFW 类 Recall 和平均前向耗时。

## 已知限制

- SFW/NSFW 为 10:1，两类的图片来源有差异。数据卡列出的许可证为 unknown。
