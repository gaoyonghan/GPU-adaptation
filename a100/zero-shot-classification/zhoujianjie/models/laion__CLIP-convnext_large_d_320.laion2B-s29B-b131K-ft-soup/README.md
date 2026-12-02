# laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup

## 文件与入口

`inference.py` 是完整验证集推理入口。`inference/runtime.py` 组织输入检查、推理、结果导出和 Top-1 评分。`inference/adapters.py` 加载本模型权重，`inference/imagenet_protocol.py` 实现固定的提示词和预处理。类别名称、提示词以及参考协议在同目录的 Python 文件中。

权重位于本模型的 `weights/`，版本由 `model_config.json` 和下载凭证记录。历史结果及指标映射在 `result/` 和 `model_config.json` 的 `current_evaluation.evaluations` 中。

## 环境与数据

在项目父目录 `/data/model inference for GPU adaptation` 执行命令。依赖与环境映射参见 `../../environment/model_environment.csv`。当前 A100 既有环境由 `../../runtime_paths.json` 中的资源根目录读取。

默认测试集为项目父目录下 `dataset/imagenet-1k/data/` 的完整 14 个验证分片，共 50,000 张图像。统一数据索引及版本凭证仍读取配置中的 `legacy_dataset_root`。可通过 `ZERO_SHOT_DATASET_ROOT`、`ZERO_SHOT_LEGACY_DATASET_ROOT` 和 `ZERO_SHOT_ASSET_ROOT` 指定其他资源位置，完整路径含空格时使用引号。

## 执行

从项目父目录运行完整推理和评分。

```bash
python "zero-shot-classification/zhoujianjie/models/laion__CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/inference.py"
```

也可进入本模型目录执行 `python inference.py`。可选的 `--check-inputs` 只检查完整数据与权重的版本、文件和评测协议。正式运行前会输出 checkpoint、数据集及官方参考值的对应关系，检查通过后执行完整推理。

新结果写入本模型 `result/<时间戳>/`，包括 `predictions.jsonl`、`ground_truth.jsonl`、`run_metadata.json`、`scoring/` 和 `metrics.json`。本次运行的前向耗时记在 `run_metadata.json` 中。完成评分后更新本模型的 `result/results.json`。

需要对已完成的本模型运行重新评分时，在项目父目录执行以下命令，并替换实际运行目录名。

```bash
python "zero-shot-classification/evaluate.py" --run-dir "zero-shot-classification/zhoujianjie/models/laion__CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/result/<时间戳>"
```
