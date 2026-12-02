# 掩码生成任务使用说明

本任务包含 `lirongfu` 贡献者的 16 个模型，支持点、框、文本和视频初始掩码等输入。各模型保留原生权重与预处理，公共评测函数统一计算 mIoU

## 1. 项目层级

本文件位于项目的 `mask-generation/` 子目录，项目根目录为 `/data/model inference for GPU adaptation`。不要将它与整理前的 `/data/lirongfu/mask-generation` 目录混用。

```text
model inference for GPU adaptation/
├── dataset/                          # 分类和掩码共享的原始数据根目录
│   ├── COCO-2017/
│   ├── DAVIS-2017/
│   ├── SA-1B-val/
│   ├── SACo-Gold/
│   └── ...
└── mask-generation/                  # 本 README 所在位置
    ├── README.md
    ├── evaluate.py                   # 全模型共用的 mIoU 评测函数与 CLI
    └── lirongfu/
        ├── README.md                 # 详细操作教程
        ├── environment/              # 依赖清单、activate.sh、run.sh 等
        ├── mask_runtime/             # 模型加载、推理、计时、导出
        ├── sources/                  # 原生依赖
        ├── maintained_sources/       # 有来源记录的适配实现
        ├── docs/                     # 数据集和评测协议
        ├── tests/
        ├── serve.py                  # 常驻模型服务入口
        └── models/
            └── facebook__sam-vit-base/
                ├── inference.py
                ├── inference/
                ├── weights/best_model.pth
                ├── result/
                └── README.md
```

代码通过自身位置定位根目录。除当前服务器的环境激活和首次 `cd` 外，下文模型、数据和包参数全部使用相对路径。

## 2. 从环境激活到全流程运行

下面的完整例子可以逐行执行，使用原版 SAM Base 和已配置的 COCO/LVIS 标注数据。

```bash
# 1、进入项目根目录。
cd "/data/model inference for GPU adaptation"

# 2、激活掩码 Python 环境；不是分类环境。
source /opt/venvs/mask-eval/bin/activate

# 3、设置当前服务器的 Node.js、缓存和临时目录。
export PATH="/opt/node-v20.19.5/bin:$PATH"
export MASK_NODE_BINARY=/opt/node-v20.19.5/bin/node
export MODEL_CACHE_ROOT=/data/lirongfu/model-cache/mask
export TMPDIR=/data/lirongfu/runtime-tmp/mask
mkdir -p "$TMPDIR"
source mask-generation/lirongfu/environment/activate.sh

# 4、确认环境和设备。
python -c 'import sys, torch, cv2; print(sys.executable); print(torch.__version__); print("CUDA:", torch.cuda.is_available()); print("OpenCV:", cv2.__version__)'
python -m pip check
node --version

# 5、加载权重、读取固定测试数据、推理、记录前向计时、导出包并评分。
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py \
  --device cuda --evaluate
```

依赖使用 Python 3.10、PyTorch `2.12.0+cu126`、torchvision `0.27.0+cu126`、transformers `4.42.3`，ONNX 模型需要 Node.js 20+。完整安装、备份恢复和无界面 OpenCV 设置见 [详细环境教程](lirongfu/README.md#2-环境安装与激活)。环境清单和 Dockerfile 见 [environment/README.md](lirongfu/environment/README.md)。

没有追加 `--evaluate` 时只推理、导出和计时，不计算 mIoU。所有后端均按自己的配置运行，不统一设置 batch 64；视频仍逐帧传播，SAM 提示批次也不等于一次处理相同数量的图片。

## 3. 不重跑推理，直接评分旧评测包

保持已激活的掩码环境，从项目根目录执行：

```bash
python mask-generation/evaluate.py \
  --run-dir mask-generation/lirongfu/models/facebook__sam-vit-base/result/COCO-2017_facebook__sam-vit-base_coco
```

公共函数仅读取包内标注、预测、协议和哈希，不加载模型、不重新推理，也不更新前向计时。它会保存包内 `metrics.json`、相应运行的结果；完整范围默认更新模型 `result/results.json`。需要原结果完全不动时，使用 [只读评测示例](lirongfu/README.md#6-保留已有结果的执行方式)，不要执行会落盘的常规 CLI。

评测包位于各模型的 `result/<数据集>_<模型>_coco/`，不在共享 `dataset/` 下。`--run-dir` 还可以选择其中真实存在的 `runs/<运行编号>/`，以评测指定历史运行。

## 4. 到哪里看结果

| 内容 | 位置（相对模型目录） |
|---|---|
| 最近完整范围的 mIoU | `result/results.json` |
| 最近发布的完整前向计时 | `result/inference_time.json` |
| 终端日志、运行状态和本次计时 | `result/runs/<运行编号>/` |
| COCO 风格评测包 | `result/<数据集>_<模型>_coco/runs/<运行编号>/` |
| 最近完整包索引 | `result/latest.json` |

`results.json` 的主结果形态为 `{"miou": 0.9}`，其中 `0.9` 表示 90%。终端或包内可能还包含 `units`、`mask_pairs`，它们是计数，不是其他精度指标。评测规则见 [数据与指标说明](lirongfu/docs/datasets.md)。

计时保存总前向秒数、样本量和平均每样本毫秒数。独立评分不改变这些时间；全流程成功才会发布模型的完整汇总计时。新包不复制图片，旧包的相对图片引用也不要求 `_decoded_images` 缓存继续存在。

## 5. 其他操作入口

- [详细教程](lirongfu/README.md)：环境恢复、逐模型/串行运行、原数据与评测包对应关系、独立评分、请求接口、结果隔离、故障判断。
- [模型目录](lirongfu/models)：各模型 README、权重、输入形式与结果。
- [数据协议](lirongfu/docs/datasets.md)：各模型固定测试范围与提示规则。
- [环境资料](lirongfu/environment/README.md)：依赖记录、运行设置和构建文件。

当前这个任务目录没有旧版 `main.py`。串行运行方法写在详细教程中，通过循环逐一调用现有模型入口；不会自动切换 Conda，也不会仅凭旧结果文件跳过模型。
