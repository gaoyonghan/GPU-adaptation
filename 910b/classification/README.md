# 昇腾 910B 图像分类

本目录提供昇腾 910B 分类模型的推理与评分说明。项目根目录随容器挂载变化时，在模型 README 中修改 `PROJECT_ROOT`。数据和环境默认随项目一起挂载，结果使用独立的新运行目录。

| 模型索引 | 清单模型数 | 环境说明 |
| --- | --- | --- |
| [zhangqiao](zhangqiao/README.md) | 23 | [环境](zhangqiao/environment/README.md) |
| [zhouyuyan](zhouyuyan/README.md) | 45 | [环境](zhouyuyan/environment/README.md) |
| [gaoyonghan](gaoyonghan/README.md) | 123 | [环境](gaoyonghan/environment/README.md) |
| [zehong](zehong/README.md) | 77 | [环境](zehong/environment/README.md) |

使用模型 README 中现有推理入口及其参数。普通分类使用 `evaluate.py`；zehong 的两个胸片模型保留各自的 `evaluate_multilabel.py`、`evaluate_chexpert_auroc.py`，不要互换。zhouyuyan 的现有代码阻塞已在模型页注明。

历史结果、原生标签空间和替代数据集等限制仍按各模型原始记录解释；单样本检查不代表全量精度验收。

## 既有任务说明

### 图像分类

## 目录与入口

```text
910b/
  dataset/
  classification/
    evaluate.py
    README.md
    zehong/
      environment/
      models/<model>/
        inference.py
        inference/
        weights/
        result/
        requirements.txt
        README.md
```

每个模型通过 inference.py 完成推理及评分包生成。公共 evaluate.py 读取已保存的预测、真实标签和评测协议，离线计算指标。模型目录中的 README 说明数据划分和标签映射，environment/model_environment.csv 指定依赖清单及 Python 版本。

## 使用方法

按[模型索引](zehong/README.md)选择模型并准备权重、数据和[运行环境](zehong/environment/README.md)。以下从 classification 任务目录启动 Bit-50 单样本检查。每次在可写位置创建独立的输出目录。

```bash
RUN_DIR="$(mktemp -d)/bit50"
python -B zehong/models/google--bit-50/inference.py --max-samples 1 --output-root "$RUN_DIR"
python -B evaluate.py --run-dir "$RUN_DIR"
```

默认权重和数据路径按入口位置解析。模型相对输入输出路径以模型目录为准，默认结果为 result/run_001，重复运行须选择新目录。公共评分器 `evaluate.py` 的相对 `--run-dir` 与 `--bundle` 以分类任务目录的上一级为基准。两个 CheXpert 专用评分器的相对路径以当前工作目录为基准。模型说明使用绝对结果路径，可从任意挂载位置运行评分。

完整推理省略 --max-samples，功能检查可加 --max-samples 1。batch、workers 等参数见模型 --help。模型权重、数据集和实际环境需单独准备。

## 结果与评分

inference_output.json 记录 completed 状态和 scoring_bundle 相对路径。评分包包含 predictions.json、annotations.json、protocol.json。evaluate.py 写入 evaluation_summary.json 和评分包内的 metrics.json，提供 Top-1、可用时的 Top-5 及其他分类指标。数据划分与指标限制按各模型协议处理。

CheXpert ViT 使用 `evaluate_multilabel.py`，CheXpert DenseNet121 使用 `evaluate_chexpert_auroc.py`。两者的指标定义和启动方式见各自模型说明。

检查完成状态、样本数与指标状态后再验收。前向计时及端到端耗时来自推理记录，离线评分不重新测量推理性能。
