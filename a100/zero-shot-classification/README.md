# 零样本分类

77 个模型位于 `zhoujianjie/models/`，模型入口为各自的 `inference.py`。权重存放在模型目录的 `weights/`，输出和已有结果位于 `result/`。数据位置及外部环境资源由 `zhoujianjie/runtime_paths.json` 和环境变量指定。

## 代码与运行资源

仓库提供 Python 源码、依赖清单、模型配置和必要的协议文件。运行前把固定 revision 的完整 checkpoint 放入对应模型的 `weights/`，并准备同级 `dataset/`、所需标准化索引和 A100 Python 环境。`model_config.json` 记录模型需要的权重文件、协议和资源路径。

已有 A100 部署中，模型历史结果及归档由服务器单独保管。从代码仓库搭建环境时，按 `model_config.json` 中的结果索引补齐运行所需的证据。共用 ImageNet 预检读取 `result/history/imagenet1k_4090.json`，原生入口会检查 `current_evaluation.evaluations` 指向的结果文件，部分独立评分脚本还会读取原预测文件。为保持相对引用，使用已有归档时保留任务目录内的原有层级。

## A100 运行

在服务器上使用以下命令设置当前 A100 环境并进入项目父目录。

```bash
cd "/data/model inference for GPU adaptation"
export PYTHONPATH="$PWD/zero-shot-classification/zhoujianjie/.venvs/zeroshot-main/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

以 MobileCLIP 为例，完整运行命令如下。

```bash
python "zero-shot-classification/zhoujianjie/models/apple__MobileCLIP-S2-OpenCLIP/inference.py"
```

追加 `--check-inputs` 可只做 CPU 输入检查。统一评分入口 `evaluate.py` 读取使用共享 ImageNet 评分格式生成的完整运行目录。原生评测模型使用各自 `model_config.json` 中的评测与结果映射。

## 数据与环境

- 共享数据默认位于同级 `dataset/`，可用 `ZERO_SHOT_DATASET_ROOT` 指定。
- ImageNet 验证集位于 `dataset/imagenet-1k/data/`。
- 标准化索引和部分原始数据仍从既有 `legacy_dataset_root` 读取，可用 `ZERO_SHOT_LEGACY_DATASET_ROOT` 指定。
- 部分原生评测需要配套的固定版本源码、评测清单和 Python 包，按各模型配置准备到 `zhoujianjie/environment_setup/` 和 `zhoujianjie/.venvs/`。支持外部资源目录的入口可用 `ZERO_SHOT_ASSET_ROOT` 指定。
- 模型依赖清单及映射在 `zhoujianjie/environment/`。

A100 共享部署的 77 个模型已通过迁移后的 GPU 小样本验证。全量评测指标和运行记录保存在 A100。
