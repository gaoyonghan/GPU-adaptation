# 图像分类：安装、推理与评测

本目录包含 58 个分类模型。每个模型使用自己的权重、原生预处理和固定测试样本定义；公共运行组件完成模型加载、推理、前向计时和预测包导出，公共评测函数读取标签与预测计算分类指标。

最近一次 A100 检查中，58 个模型均完成了实际受限样本的推理、导出、评测和计时保存；58 个已有评测包也均能独立评分。这是运行链路检查，不代表重新完成了全部测试集或复现了公开精度。

## 1. 先确认目录和运行位置

本文中的“项目根目录”是 `/data/model inference for GPU adaptation`，不是本 README 所在的 `classification/lirongfu`。所有模型、数据和评测包参数都按项目根目录解析。

```text
model inference for GPU adaptation/
├── dataset/                         # 原始测试数据，多模型共享一份
│   ├── dewa_dog_emotion/
│   ├── imagenet_1k_val/
│   ├── _fashion_mnist/
│   ├── _mnist/
│   ├── _trashnet/
│   └── ...
└── classification/
    ├── evaluate.py                  # 公共分类评测入口
    └── lirongfu/
        ├── README.md
        ├── environment/             # 依赖清单、环境设置与启动脚本
        ├── classification_runtime/  # 加载、预处理、推理、计时与包导出
        ├── sources/                 # 模型使用的原生代码
        ├── docs/                    # 数据来源与固定划分说明
        ├── tests/
        ├── serve.py                 # 常驻模型的逐行 JSON 服务
        └── models/
            └── Dewa__dog_emotion_v3/
                ├── inference.py
                ├── inference/      # 模型配置与源码依赖清单
                ├── weights/
                │   └── best_model.pth
                ├── result/
                └── README.md
```

`weights/best_model.pth` 是本项目的可移植权重包，包含对应模型的权重与必要配置。直接运行该模型的 `inference.py`，不要把这个包当作普通 `state_dict` 自行加载。

原数据仍放在根目录 `dataset/`；推理生成的评测包放在各模型 `result/`，不再放回共享数据目录。分类包使用 ImageNet 风格的分类标签/预测约定，实际保存为 `annotations.json`、`predictions.json`、`protocol.json`；无需再复制一个图片文件夹。不需要 `_decoded_images` 图片缓存即可推理和评分。

## 2. 环境准备

### 2.1 当前服务器：直接激活已有环境

按顺序执行：

```bash
# 1、进入项目根目录；目录名有空格，保留引号。
cd "/data/model inference for GPU adaptation"

# 2、激活 Python 环境。这是 venv，不需要 conda activate。
source /opt/venvs/classification-eval/bin/activate

# 3、设置缓存和临时文件位置，再加载任务运行设置。
export MODEL_CACHE_ROOT=/data/lirongfu/model-cache/classification
export TMPDIR=/data/lirongfu/runtime-tmp/classification
mkdir -p "$TMPDIR"
source classification/lirongfu/environment/activate.sh

# 4、确认正在使用正确的 Python 和 GPU。
python -c 'import sys, torch; print(sys.executable); print(torch.__version__); print("CUDA:", torch.cuda.is_available())'
python -m pip check
```

当前依赖记录使用 Python 3.10、PyTorch `2.8.0+cu126`、torchvision `0.23.0+cu126`、TensorFlow `2.15.1`、Mamba `2.2.6.post3`。完整版本见 [classification-eval.txt](environment/classification-eval.txt)。

`environment/activate.sh` 只设置离线加载、Keras 配置和缓存位置，不安装依赖，也不会切换 Python 环境。每个新终端都要先激活 `/opt/venvs/classification-eval`。不要在分类环境中安装掩码任务的依赖清单。

### 2.2 环境丢失时：从已有压缩包恢复

以下仅在 `/opt/venvs/classification-eval` 不存在时使用。压缩包应恢复到原来的 `/opt/venvs`，其激活脚本记录了这个位置；不要直接在 `/data` 挂载盘上解压后执行 Python。

```bash
# 1、进入备份目录确认压缩包存在。
cd /data/lirongfu
ls -lh classification-eval-20261202_043401.tar.gz

# 2、环境目录不存在才解压；已有目录时停止，不覆盖。
if [ -e /opt/venvs/classification-eval ]; then
  echo "分类环境已存在，未执行恢复。"
else
  mkdir -p /opt/venvs
  tar -xzf classification-eval-20261202_043401.tar.gz -C /opt/venvs
fi

# 3、重新执行 2.1 节的激活和检查命令。
```

这是当前 Linux/Python 3.10 容器的环境备份，不是跨操作系统的安装包。容器驱动和系统共享库仍需存在，尤其 TensorFlow 的 GPU 运行库不能只靠 Python 包版本判断。

### 2.3 没有可恢复环境时：使用已有安装脚本

服务器的 `/data/lirongfu/install_model_environments.sh` 会安装分类、掩码两套环境，使用阿里云 PyPI 镜像，PyTorch 从其 CUDA wheel 源获取。已有环境可以使用上一节的激活方式，不需要重复运行安装。

```bash
# 全新配置；会安装两套任务环境，耗时取决于下载和 Mamba 编译。
bash /data/lirongfu/install_model_environments.sh

# 仅用于两套依赖快照已经装完、在 Mamba/Node 阶段中断的情况：
# bash /data/lirongfu/install_model_environments.sh --resume
```

该脚本是当前服务器的辅助文件，不在本贡献者目录中。新部署需要保留它，或者参考 [environment/README.md](environment/README.md) 中的 Dockerfile 与依赖清单。Mamba 源码编译需要完整 CUDA 开发工具链；`nvidia-cuda-nvcc-cu12` wheel 本身不提供完整的 `nvcc` 命令。

无桌面容器如遇 `ImportError: libGL.so.1`，可在已激活的分类环境中重新安装相同版本的无界面 OpenCV，不变更 NumPy 或 PyTorch：

```bash
python -m pip install --force-reinstall --no-deps \
  opencv-python-headless==4.11.0.86 \
  --index-url https://mirrors.aliyun.com/pypi/simple/ --timeout 120 --retries 3
```

## 3. 推荐示例：一个命令完成推理和评测

完成第 2.1 节后，从项目根目录执行：

```bash
# 1、加载 Dewa 模型的开源权重，读取固定测试集，执行推理。
# 2、保存预测包和本次前向计时。
# 3、--evaluate 自动调用公共评测函数并保存指标。
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64 --evaluate
```

这个示例使用 `dataset/dewa_dog_emotion/`，无需手动传入数据集。其他模型也从自己的配置与权重包读取固定测试样本和标签映射，不会自动选用训练集替代测试集；具体划分见各模型 README 和 [数据协议](docs/datasets.md)。

也可以使用等价的启动脚本：

```bash
bash classification/lirongfu/environment/run.sh \
  Dewa__dog_emotion_v3 --device cuda --batch-size 64 --evaluate
```

全量成功评分会更新该模型的 `result/results.json` 和 `result/inference_time.json`。若希望保留原汇总值，使用第 6 节的输出隔离方式。

## 4. 分两步执行：先推理，再独立评测

### 4.1 只做推理、计时和评测包导出

```bash
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64
```

不带 `--evaluate` 时不会计算指标。本次计时和执行日志仍保存到 `result/runs/<运行编号>/`；完整范围的模型汇总计时在全流程成功评分后才发布。

### 4.2 对刚生成或原来保存的包评分

```bash
python classification/evaluate.py \
  --run-dir classification/lirongfu/models/Dewa__dog_emotion_v3/result/dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet
```

公共脚本读取包根目录的 `inference_output.json` 定位对应运行，然后校验标注、预测、类别和文件哈希。无需加载权重，不会再执行推理，也不会更新推理计时。输出位置：

- 运行包内的 `metrics.json`：该次完整指标。
- 包根目录的 `evaluation_summary.json`：本次公共评测汇总。

这条命令不更新模型顶层的 `result/results.json`。如需同时更新顶层结果，可显式调用已有包装函数：

```bash
python - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("classification/lirongfu").resolve()))
from classification_runtime.bundles import score_bundle
from classification_runtime.context import ModelContext

model = Path("classification/lirongfu/models/Dewa__dog_emotion_v3").resolve()
context = ModelContext.from_model_dir(model)
result = score_bundle(model, paths=context, publish=True)
print("Top-1 Accuracy:", result["metrics"]["top1_accuracy"])
PY
```

该包装函数按模型 `result/latest.json` 选择包，写入顶层结果；不会重新计算前向计时。不要把它用于本文末尾“保持旧结果不动”的检查场景。

### 4.3 选择某一次历史运行

先读取已有索引，得到准确的运行目录：

```bash
python -m json.tool classification/lirongfu/models/Dewa__dog_emotion_v3/result/latest.json
```

将其中 `bundle` 字段的相对值接在该模型 `result/` 后，作为公共脚本的 `--bundle` 参数。例如路径形态为：

```text
classification/lirongfu/models/Dewa__dog_emotion_v3/result/
  dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet/runs/<实际运行编号>/
```

`<实际运行编号>` 要替换为磁盘上真实存在的目录名，不能直接照抄。`--bundle` 指向包含 `protocol.json` 的运行目录；`--run-dir` 指向包含 `inference_output.json` 的包根目录。评测脚本不接受 `--模型名` 参数。

## 5. 结果、评测包和日志的位置

以 Dewa 模型为例：

```text
models/Dewa__dog_emotion_v3/result/
├── results.json                     # 最近发布的全量评测指标
├── inference_time.json              # 最近发布的完整前向计时
├── latest.json                      # 最近一次完整预测包的相对路径
├── dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet/
│   ├── inference_output.json        # 包完成状态与运行位置
│   ├── evaluation_summary.json      # 手动 --run-dir 评测生成
│   └── runs/<运行编号>/
│       ├── annotations.json         # 分类真值和类别表
│       ├── predictions.json         # 原生预测类别和已有 Top-k 排序
│       ├── protocol.json            # 样本范围、指标规则及哈希
│       └── metrics.json             # 调用评测后生成
└── runs/<运行编号>/
    ├── stdout.log                   # 该次推理日志
    ├── status.json                  # 执行状态、参数、起止时间、错误
    ├── execution.json               # 实际后端、设备和批次
    ├── evaluation_bundle.json       # 对应评测包的位置
    └── inference_time.json          # 该次运行的前向计时
```

Top-1 Accuracy 是正确分类数除以参与评分的样本数。公共评分器还保存可计算的 Top-5、平衡准确率及 P/R/F1 等指标，结果中主准确率字段为 `metrics.top1_accuracy`，值域为 0 到 1；例如 `0.90` 表示 90%。不是每个模型都有 Top-5：类别少于 5 类或原输出没有排名时会注明原因。

计时 JSON 以模型名为键，内部字段如下；示例数字仅说明单位：

```json
{
  "Dewa__dog_emotion_v3": {
    "total_latency_s": 10.0,
    "sample_count": 1000,
    "avg_latency_ms": 10.0
  }
}
```

计时只统计前向计算及必要的设备同步，不包含权重加载、图片读取、预处理、导出和指标计算。平均毫秒数等于总前向秒数乘以 1000，再除以样本量；batch 64 并不表示按批次数作分母。

## 6. 保留已有结果：隔离输出或只读评分

下面两种方式按用途选择，不要与正常发布结果的命令混用。

### 6.1 重新推理，结果写到项目外

```bash
export CLASSIFICATION_RESULT_ROOT=/data/lirongfu/classification-new-results
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64 --evaluate
unset CLASSIFICATION_RESULT_ROOT
```

该模型的新结果、包和运行日志将保存到 `/data/lirongfu/classification-new-results/Dewa__dog_emotion_v3/`。原模型 `result/` 不会被替换。缓存和临时解包仍使用第 2.1 节设置的位置。

### 6.2 单独评测已保存的包

```bash
python classification/evaluate.py \
  --bundle classification/lirongfu/models/Dewa__dog_emotion_v3/result/dewa_dog_emotion_Dewa__dog_emotion_v3_imagenet/runs/<实际运行编号>
```

公共评测器会在选中的包内写入 `metrics.json`，不会推理，也不会更新模型顶层 `results.json` 或计时文件。该原版公共接口没有只读模式；如果不希望改动包文件，请先将整个评测包复制到项目外的临时位置，再对副本评分。

## 7. 多模型串行执行

当前目录没有旧版统一 `main.py`。以下是在终端串行调用各模型入口的方式；保持每次只加载一个模型。失败的模型会记录错误并继续后面的模型。这是重新运行，不会根据旧 `results.json` 自动跳过。

```bash
log_dir="/data/lirongfu/classification-logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$log_dir"
for model_dir in classification/lirongfu/models/*; do
  [ -f "$model_dir/inference.py" ] || continue
  model="${model_dir##*/}"
  echo "开始：$model"
  if (set -o pipefail; python -u "$model_dir/inference.py" \
      --device cuda --batch-size 64 --evaluate 2>&1 | tee "$log_dir/$model.log"); then
    echo "通过：$model"
  else
    echo "失败，继续下一个模型：$model"
  fi
done
```

先执行第 6.1 节的 `export CLASSIFICATION_RESULT_ROOT=...`，也可让整轮输出与原结果隔离。结束后 `unset CLASSIFICATION_RESULT_ROOT`。上面的排除名单只反映本次检查发现的问题，不是永久禁用名单。

## 8. 自己的图片与常驻推理服务

自备图片放到项目根目录下自己的输入目录，例如 `inputs/example.jpg`，再运行：

```bash
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --image inputs/example.jpg --device cuda
```

`inputs/example.jpg` 是示例占位文件，需要自行提供。单图模式打印预测，保存本次执行/计时，不计算没有真值的图片准确率；不要加 `--evaluate`。

连续处理多张用户图片时，可使用常驻服务，只加载一次模型：

```bash
python -u classification/lirongfu/serve.py \
  --model Dewa__dog_emotion_v3 --device cuda --input-root .
```

等待模型加载后，在同一终端每行输入一个请求：

```json
{"id":"image-1","image":"inputs/example.jpg"}
```

服务返回 `id` 和 `prediction`，日志走标准错误；它不执行固定测试集、不导出基准评测包，也不计算分类指标。按 `Ctrl+D` 结束输入并退出。

## 9. 参数与常见问题

| 参数 | 用途 |
|---|---|
| `--device cuda` | 请求 GPU，常规基准示例均使用此设置 |
| `--batch-size 64` | 图像批大小；默认也是 64 |
| `--evaluate` | 推理后调用公共评测并保存结果 |
| `--image 相对路径` | 只推理用户图片，不做基准评分 |
| `--checkpoint 相对路径` | 显式选择本模型兼容的可移植权重包 |
| `--output 相对路径` | 指定指标 JSON 输出；不改变原始数据和权重路径 |
| `--check` | 解包校验入口；不能代替实际推理检查 |
| `--help` | 显示当前代码实际支持的参数 |

- **为什么激活任务设置后仍缺依赖？** `environment/activate.sh` 不选择 Python。先用 `source /opt/venvs/classification-eval/bin/activate`，再执行任务设置。
- **为什么评测后汇总计时没变化？** 评测不做前向推理。只有完整推理并成功发布评分后，才更新模型顶层 `inference_time.json`。
- **为什么没有新的结果？** 不带 `--evaluate` 只导出包；查看本次 `runs/<运行编号>/status.json` 和 `stdout.log`，不要仅看原来就存在的顶层结果。
- **为什么首次加载长时间没有 GPU 占用？** 权重解包、挂载盘读取及 JIT 编译都可能先占用 CPU/存储。终端和本次日志共同判断进度。
- **没有 `_decoded_images` 能评分吗？** 可以。当前分类包评分使用标注和预测，不读取该缓存的图片。

此前两项失败已修复并完成小样本复测：`Vishaltiwari2019__food_classifier_one` 使用独立 cuDNN 8 运行库后，TensorFlow 2.15.1 可发现 A100；`jameslahm__lsnet_b` 在加载官方模型定义时显式注册了 `lsnet_b`。两者均完成推理、评测和隔离结果保存。安装脚本会把 TensorFlow 所需 cuDNN 8 放在分类 venv 的 `tf-cudnn8/`，分类 `activate.sh` 会优先加载它，不会替换 PyTorch 所需的 cuDNN 9。

更详细的数据来源见 [docs/datasets.md](docs/datasets.md)，每个模型的具体设置见其 `models/<模型>/README.md`。开发检查和环境镜像资料分别保留在 `tests/` 与 `environment/`。
