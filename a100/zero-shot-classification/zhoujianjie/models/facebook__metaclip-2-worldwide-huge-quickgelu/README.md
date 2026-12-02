# facebook/metaclip-2-worldwide-huge-quickgelu

本目录集中存放该模型的 A100 运行代码、结果和来源索引。

运行入口为 `inference/a100/imagenet_top1.py`。最新结果为 `result/a100_final_six/metrics.json`。
`inference/a100/sources.json` 将任务、脚本与结果逐项对应，路径以当前模型目录为基准。

任务为 ImageNet-1K validation 全量零样本分类，50,000 张图像，历史 Top-1 为 81.29%。
预测明细为 `result/a100_final_six/predictions.jsonl`，运行预检为同目录 `preflight.json`。
兼容运行库入口为 `cache/torch_runtime`，实际文件保存在 A100 的 `final_six` 运行区。
新运行默认输出到 `result/imagenet1k_top1_run/`，可通过 `A100_RUN_DIR` 设置输出目录。

## A100 环境中的运行方式

在已配置的 A100 环境中，使用 `/data/zhoujianjie` 作为工作目录。
脚本使用该机器的 `.venvs/` 和 `environment_setup/` 共享环境，数据集统一位于主项目的 `dataset/raw/`。

```bash
cd /data/zhoujianjie
python model_inference_for_GPU_adaptation/zero-shot-classification/zhoujianjie/models/facebook__metaclip-2-worldwide-huge-quickgelu/inference/a100/imagenet_top1.py
```

运行入口保留 checkpoint、数据集、协议与参考值的预检。本次归并完成文件对应、路径和 Python 语法检查，运行验证状态为 `static_checks_only`。

`result/a100_final_six/` 保存已有运行的指标、预测及原始证据。其中原始证据里的路径记录执行时的位置，当前入口和结果对应关系以 `inference/a100/sources.json` 为准。
通用 `inference.py` 的交付状态可在 `model_config.json` 查看，本次归并的专用入口记录在 `a100_delivery` 字段。
