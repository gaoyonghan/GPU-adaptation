# microsoft/dit-base-finetuned-rvlcdip

权重来自 [模型发布页](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/tree/87fb1d94bf7aad1469a1aabe19a4666da28c4947)，固定 revision 为 `87fb1d94bf7aad1469a1aabe19a4666da28c4947`。 `weights/` 使用 `config.json`、`preprocessor_config.json`、`pytorch_model.bin`，校验值见 `weights/model_files.sha256`。

使用 [RVL-CDIP Parquet 发布版](https://huggingface.co/datasets/chainyo/rvl-cdip/tree/66f430a1252ea1732413a80a56a1b6e8bc74264e) 的完整 `test` 划分，共 15 个分片、40,000 条记录、16 类。正式推理覆盖全部 39,999 张可解码图片，排除 1 张[已知损坏的 TIFF](https://huggingface.co/datasets/chainyo/rvl-cdip/discussions/1)，排除项及其校验值见 `inference/spec.json`。数据位于 `dataset/RVL-CDIP/`，固定版本及校验值见 `inference/spec.json`。模型按类别名称映射标签，并核对官方 `test.txt` 的各类别样本数。

激活 [wangxu_musa](../../environment/README.md)，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/microsoft_dit-base-finetuned-rvlcdip'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/microsoft_dit-base-finetuned-rvlcdip'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 可指定 MUSA 卡号。默认选择可用显存最大的 S5000，复测用 `--output-dir` 指向新的运行目录。 `--smoke` 仅检查第一批 32 张，并在摘要标明范围。

固定 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批，关闭 AMP 和 TF32。同步计时覆盖单批前向，排除预热、输入传输和后处理。

首次运行默认输出 `result/run_001/`。首次运行曾因上文所述坏图中断，失败目录已清理。复跑请使用上方命令生成新的运行目录。正式运行输出包含摘要、日志、源码快照、样本清单以及预期的公共评分 bundle。报告 Top-1、Top-5 和平均前向耗时。

## 已知限制

- Parquet 未提供原始 TIFF 路径。每张图片使用分片名和零起始行号标识，按分片及行号顺序处理。
- 原始基准已报告存在训练集与测试集近重复。

## S5000 全量实测

北京时间 2026-12-03 08:54:24 完成并通过公共评分核验。结果见 [result/run_002/](result/run_002/)，覆盖原测试集的全部 39,999 张可解码图片、16 类，已知损坏的 1 张按前文记录排除。Top-1 93.3448%，Top-5 99.1750%，平均前向 2.0740 ms/张。
