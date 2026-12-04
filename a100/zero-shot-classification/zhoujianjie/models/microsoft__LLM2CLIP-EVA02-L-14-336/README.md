# microsoft/LLM2CLIP-EVA02-L-14-336

本目录集中存放该模型的 A100 运行代码、结果和来源索引。

运行入口为 `inference/a100/run_llm2clip_imagenet_a100.py`。最新结果为 `result/a100_final_six/metrics.json`。
`inference/a100/sources.json` 将任务、脚本与结果逐项对应，路径以当前模型目录为基准。

ImageNet-1K 分类工程基线使用 50,000 张验证图像，历史 Top-1 为 71.0%。
该基线缺少同 checkpoint、同协议的官方 Top-1 参考值，验收类型为 `engineering_baseline`。
预测明细为 `result/a100_final_six/predictions.jsonl`，预检为同目录 `preflight.json`。
Urban1K 原生检索入口为 `inference/a100/run_urban1k.py`，对应结果为 `result/native_apex_fallback_20261129T075853Z/metrics.json`。
完整视觉 checkpoint、配套 Llama 文本 checkpoint 和官方代码由 `environment_setup` 提供，具体位置见 `inference/llm2clip_native.py` 的路径常量。
两个入口共用 EVA-CLIP 视觉注意力的 PyTorch SDPA 兼容实现。ImageNet 分类结果由 `inference.py` 保存到新的结果目录。

## A100 环境中的运行方式

在模型目录运行以下命令。环境和权重来自共享项目，图像和文本来自共享项目的 `dataset/`。

```bash
python inference.py  # ImageNet classification
python inference/a100/run_urban1k.py  # Urban1K retrieval
```

运行入口保留 checkpoint、数据集、协议与参考值的预检。Urban1K 入口读取共享目录中已解压的图像和文本。

`result/a100_final_six/` 保存已有运行的指标、预测及原始证据。其中原始证据里的路径记录执行时的位置，当前入口和结果对应关系以 `inference/a100/sources.json` 为准。
通用 `inference.py` 的交付状态可在 `model_config.json` 查看，本次归并的专用入口记录在 `a100_delivery` 字段。
