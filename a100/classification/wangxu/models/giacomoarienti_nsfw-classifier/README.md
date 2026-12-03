# giacomoarienti/nsfw-classifier

## A100 运行

按[共享环境说明](../../environment/README.md)激活 `wangxu-a100`，
从仓库根目录执行以下命令。设备默认 `cuda:0`。

```bash
model='classification/wangxu/models/giacomoarienti_nsfw-classifier'
run="$PWD/$model/result/full_a100_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -u -B "$model/inference.py" --output-dir "$run" &&
python -u -B classification/evaluate.py --run-dir "$run"
```

使用 FP32、eager、batch 32、4 个 DataLoader workers、CPU intra-op/inter-op 各 1、1 批预热。
AMP 和 TF32 均关闭。计时区间为输入传输后、前向开始前同步 CUDA 到前向结束后再次同步 CUDA。

<!-- wangxu-a100-result:start -->
## A100 正式评测结果

- 运行目录：[`full_a100_20261128_112131_266640`](result/full_a100_20261128_112131_266640/)
- 评测范围：26,483 张图片。
- [运行摘要](result/full_a100_20261128_112131_266640/summary.json) · [评分结果](result/full_a100_20261128_112131_266640/standardized_classification/metrics.json)
<!-- wangxu-a100-result:end -->

## 权重和数据

[模型仓库](https://huggingface.co/giacomoarienti/nsfw-classifier)，revision `29f43cab33874e62db8a1973bd0f84b0c69ff057`。
`weights/` 包含权重、配置和 SHA-256 清单。
预处理采用官方 ViT 图像处理器，输入为 224×224 RGB。

[数据集](https://huggingface.co/datasets/strangerguardhf/NSFW-MultiDomain-Classification)，revision `47f3b485a1fc38d4887103d5c1340b6c1bfa9f2c`。
使用 `dataset/NSFW-MultiDomain-Classification` 中的 26,483 张图片。
模型输出 → 公共评分类别：0 drawings → 0 drawings, 1 hentai → 1 hentai, 2 neutral → 2 neutral, 3 porn → 3 porn, 4 sexy → 4 sexy。

## 输出

每次运行在 `result/<run-id>/` 保存 `summary.json`、运行日志、样本清单、逐图预测和标准分类评分包。
公共评分器将指标写入 `standardized_classification/metrics.json`。
报告指标为Accuracy（Top-1）、Macro-F1 和平均前向耗时。

## 已知限制

- 发布数据未提供独立测试切分，训练集重叠未核实。anime drawing 对应模型的 drawings。五个类别全部参与 Top-5，指标恒为 100%，正式对比使用 Top-1 和 Macro-F1。
