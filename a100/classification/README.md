# 图像分类任务

本目录是已迁移的分类模型项目，包含 58 个模型。每个模型使用自己的开源权重、预处理和测试数据配置；公共分类评测入口统一为本目录的 `evaluate.py`。模型推理先生成分类评测包，再由公共评测函数读取包内真值和预测计算指标。

## 目录结构

```text
model inference for GPU adaptation/
├── dataset/                                  # 分类与掩码任务共享的原始数据
│   ├── dewa_dog_emotion/
│   ├── imagenet_1k_val/
│   ├── _fashion_mnist/
│   └── ...
└── classification/                           # 本 README 所在位置
    ├── README.md
    ├── evaluate.py                            # 所有分类模型共用的评测入口
    └── lirongfu/
        ├── README.md                          # 分类项目运行教程
        ├── environment/                       # 环境归档、恢复脚本、依赖和激活脚本
        ├── classification_runtime/            # 共享推理、计时和评测包导出代码
        ├── sources/                            # 模型所需上游源码
        ├── docs/                               # 数据集、固定划分与评测说明
        ├── tests/                              # 接口和回归检查
        ├── serve.py                            # 单模型常驻预测服务
        └── models/                             # 共 58 个模型目录
            └── Dewa__dog_emotion_v3/
                ├── README.md                   # 当前模型的数据和命令示例
                ├── inference.py                # 当前模型的推理入口
                ├── inference/                  # 模型配置及其专用源码清单
                ├── weights/                    # 当前模型权重
                └── result/                     # 该模型的评测包、指标、计时与日志
```

分类评测包由推理程序写在相应模型的 `result/` 内，采用 ImageNet 风格的类别/预测记录。公共 `evaluate.py` 直接读取该包，不需要单独的图片缓存，也不需要每个模型私有的评测脚本。

## 环境准备

每个模型共用一套 `classification-eval` 环境。首次部署或环境丢失时，恢复器校验本目录 `lirongfu/environment/` 中的归档并解压到 `/opt/venvs/classification-eval`；目标环境已存在时会跳过，不覆盖。该恢复器只解压，不会替当前终端激活环境。

从项目上一级目录执行：

```bash
cd "/home/ubuntu/横向"

# 仅首次恢复/环境丢失时运行
/usr/bin/python3.10 classification/lirongfu/environment/activate_venv.py venv

# 每个新终端都执行这两条
source /opt/venvs/classification-eval/bin/activate
source classification/lirongfu/environment/activate.sh

# 进入分类项目目录
cd classification
python -c 'import torch, tensorflow; print(torch.cuda.is_available(), tensorflow.config.list_physical_devices("GPU"))'
```

详细依赖、环境备份和故障处理见 [分类环境说明](lirongfu/environment/README.md)。模型共用这套环境，不需要逐模型安装依赖。

## 单模型完整推理和评测

以下以犬只情绪模型为例。完成上面的环境激活后，从 `classification/` 目录执行：

```bash
python -u lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64 --evaluate
```

这条命令会按模型配置读取固定测试数据，加载权重并推理，保存预测包及本次运行信息，然后调用公共 `evaluate.py` 计算指标。完整运行会更新该模型 `result/results.json` 和 `result/inference_time.json`。模型数据集、划分和类别映射见对应模型 README 及 [数据协议](lirongfu/docs/datasets.md)。

也可以分两步操作：

```bash
# 仅推理、计时并导出评测包
python -u lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64

# 再调用唯一的公共评测函数；路径指向该模型的评测包根目录
python evaluate.py \
  --run-dir lirongfu/models/Dewa__dog_emotion_v3/result/dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet
```

独立评分不重新推理、不改推理计时；它在评测包内保存 `metrics.json`，并写入该包的 `evaluation_summary.json`。如果需要指定一个历史运行，可将 `--run-dir` 指向包下实际存在的 `runs/<运行编号>/` 目录。

## 结果和日志

以 `Dewa__dog_emotion_v3` 为例：

```text
lirongfu/models/Dewa__dog_emotion_v3/result/
├── results.json                         # 最近发布的完整评测结果
├── inference_time.json                  # 完整前向推理时延汇总
├── latest.json                          # 最近完整评测包索引
├── runs/<运行编号>/                     # 本次日志、状态和计时
└── dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet/
    ├── inference_output.json            # 评测包完成标记
    ├── evaluation_summary.json          # 公共评测摘要
    └── runs/<运行编号>/
        ├── annotations.json             # 真值类别
        ├── predictions.json             # 模型预测类别及可用排序
        ├── protocol.json                # 数据范围和评测规则
        └── metrics.json                 # 公共评测结果
```

主分类指标为 Top-1 Accuracy。计时只统计模型前向计算及必要的设备同步，不包括权重加载、数据读取、预处理、评测包导出或指标计算。各模型的任务和数据不同，解读结果时请同时查看对应 README 与包内 `protocol.json`。

## 运行单张图片

用户图片预测不等于基准评测，因为没有对应真值标签：

```bash
python -u lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --image dataset/example.jpg --device cuda
```

将示例路径替换为实际图片。单图预测不计算准确率，不要添加 `--evaluate`。

## 运行前保护已有结果

默认全量 `--evaluate` 会更新该模型顶层 `results.json`、`inference_time.json` 和最新包索引。要做小样本检查或避免写入原结果，可将结果根目录重定向到项目外：

```bash
export CLASSIFICATION_RESULT_ROOT=/tmp/classification-check
python -u lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64 --max-samples 2 --evaluate
unset CLASSIFICATION_RESULT_ROOT
```

受限样本运行不会覆盖完整范围结果；测试输出将放在指定的新结果根目录。批量运行命令、全部参数和日志说明见 [分类模型运行教程](lirongfu/README.md)。
