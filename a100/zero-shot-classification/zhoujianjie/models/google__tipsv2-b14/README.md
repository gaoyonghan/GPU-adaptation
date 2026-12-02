# google/tipsv2-b14

本目录集中存放该模型的 A100 运行代码、结果和来源索引。

运行入口为 `inference/a100/run_tipsv2_restored_a100.py`。最新结果为 `result/a100_final_six/summary.json`。
`inference/a100/sources.json` 将任务、脚本与结果逐项对应，路径以当前模型目录为基准。

任务为 ImageNet-1K 20-NN，使用完整训练集作参考库、50,000 张验证图像作查询。
原始特征修复与复评分脚本为 `inference/a100/repair_imagenet_features.py`。
当前目录内的两个入口均只处理当前模型。
特征缓存入口为 `cache/imagenet1k_20nn/original_features`，修复补丁入口为 `cache/imagenet1k_20nn/repair_patches`，实际文件保存在 A100 的 `final_six` 运行区。
`original_preflight.json`、`original_summary.json` 记录原始特征运行，`repair_preflight.json`、`summary.json`、`top1_predictions.npy` 记录后续修复与评分。
完整入口的新结果写入 `result/imagenet1k_20nn_full/`，修复入口的新结果默认写入 `result/imagenet1k_20nn_repair/`。

## A100 环境中的运行方式

在已配置的 A100 环境中，使用 `/data/zhoujianjie` 作为工作目录。
脚本使用该机器的 `.venvs/` 和 `environment_setup/` 共享环境，数据集统一位于主项目的 `dataset/raw/`。

```bash
cd /data/zhoujianjie
python model_inference_for_GPU_adaptation/zero-shot-classification/zhoujianjie/models/google__tipsv2-b14/inference/a100/run_tipsv2_restored_a100.py
```

运行入口保留 checkpoint、数据集、协议与参考值的预检。本次归并完成文件对应、路径和 Python 语法检查，运行验证状态为 `static_checks_only`。

`result/a100_final_six/` 保存已有运行的指标、预测及原始证据。其中原始证据里的路径记录执行时的位置，当前入口和结果对应关系以 `inference/a100/sources.json` 为准。
通用 `inference.py` 的交付状态可在 `model_config.json` 查看，本次归并的专用入口记录在 `a100_delivery` 字段。
