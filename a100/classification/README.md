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

## 启动分类项目

分类的 58 个模型共用服务器环境 `/opt/venvs/classification-eval`。按下面顺序执行即可：恢复器会在环境不存在时从 `classification/lirongfu/environment/classification-eval.tar.gz` 解压；环境已存在时自动跳过，不覆盖。随后在当前终端激活环境和任务设置，并进入分类目录。

```bash
# 1、进入服务器上的项目根目录
cd "/data/model inference for GPU adaptation"

# 2、恢复环境；目标环境已存在时只检查并跳过解压
/usr/bin/python3.10 classification/lirongfu/environment/activate_venv.py venv

# 3、激活共享 Python 环境及分类任务设置
source /opt/venvs/classification-eval/bin/activate
source classification/lirongfu/environment/activate.sh

# 4、进入分类任务目录
cd classification

# 5、确认当前 Python 和 GPU 可用
which python
python -c 'import torch, tensorflow as tf; print("torch:", torch.__version__, "CUDA:", torch.cuda.is_available()); print("TensorFlow GPU:", tf.config.list_physical_devices("GPU"))'
```

恢复命令只解压，不会另开终端，也不替代后面的 `source` 激活命令。每次新开终端都从第 1 步执行；模型之间不需要重新安装或切换环境。环境包、依赖版本和恢复脚本说明见 [分类环境 README](lirongfu/environment/README.md)。

## 单模型完整推理和评测

以下以犬只情绪模型为例。完成“启动分类项目”后，确认当前目录为项目中的 `classification/`：

```bash
python -u lirongfu/models/Dewa__dog_emotion_v3/inference.py --device cuda --batch-size 64 --evaluate
```

该命令按模型配置读取固定测试数据和类别映射，加载 `weights/` 中的模型权重并推理，随后生成评测包、计时及运行日志，并调用唯一公共脚本 `classification/evaluate.py` 评分。全量成功后会更新该模型 `result/results.json`、`result/inference_time.json` 和最新评测包索引。模型实际使用的数据集、划分及类别映射见对应模型 README 和[数据协议](lirongfu/docs/datasets.md)。

也可以分两步操作：

```bash
# 仅推理、计时并导出评测包
python -u lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64

# 再调用唯一的公共评测函数；路径指向该模型的评测包根目录
python evaluate.py \
  --run-dir lirongfu/models/Dewa__dog_emotion_v3/result/dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet
```

第一条命令只生成预测包，不计算指标。第二条命令不会加载模型或重新推理；公共 `evaluate.py` 根据包根目录的 `inference_output.json` 找到已完成的运行，核验评测包后计算指标。评测结果写在该包的 `runs/<运行编号>/metrics.json` 和包根目录的 `evaluation_summary.json`；该独立评分命令不更新模型顶层 `result/results.json`，也不改前向计时。需要评分历史运行时，可将 `--run-dir` 改为包根目录下实际存在的 `runs/<运行编号>/`。查看支持的参数：

```bash
python evaluate.py --help
```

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

