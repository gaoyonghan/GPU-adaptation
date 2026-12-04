# microsoft/colipri

本目录集中存放该模型的 A100 运行代码、结果和来源索引。

运行入口为 `inference/a100/run_colipri_restored_a100.py`。最新结果为 `result/a100_final_six/metrics.json`。
`inference/a100/sources.json` 将任务、脚本与结果逐项对应，路径以当前模型目录为基准。

原生 CT-RATE 结果和 1,551 个体积的预测保存在 `result/native_ctrate_restored/`。
逐异常二分类评分脚本为 `inference/a100/score_colipri_binary.py`，16 项异常合计 24,816 次二分类判断，宏平均 accuracy 为 64.1561895551%。
该二分类统计的验收类型为 `engineering_baseline`，官方二分类 accuracy 参考值为空。
逐项指标为 `result/a100_final_six/per_finding.csv`，冻结评测清单为 `inference/source/colipri_ctrate_official_preflight.json`。
完整体积位于共享项目的 `dataset/ctrate/`，配套文本权重位于本模型 `weights/BiomedVLP-CXR-BERT-specialized/`。
专用依赖由共享项目的 `.venvs/zeroshot-colipri/` 提供，版本记录在 `requirements.txt`。

## A100 环境中的运行方式

在已配置的 A100 环境中，进入本模型目录后运行。
脚本使用该机器的 `.venvs/` 和 `environment_setup/` 共享环境，数据集统一位于共享项目的 `dataset/`。

```bash
cd "/data/model inference for GPU adaptation/zero-shot-classification/zhoujianjie/models/microsoft__colipri"
python inference.py
```

运行入口保留 checkpoint、数据集、协议与参考值的预检。检查入口和文件时可运行 `python inference.py --check-inputs`。

`result/a100_final_six/` 保存已有运行的指标、预测及原始证据。其中原始证据里的路径记录执行时的位置，当前入口和结果对应关系以 `inference/a100/sources.json` 为准。
通用 `inference.py` 的交付状态可在 `model_config.json` 查看，本次归并的专用入口记录在 `a100_delivery` 字段。
