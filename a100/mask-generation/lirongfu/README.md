# 掩码生成：环境、推理、COCO 包与 mIoU 评测

本目录包含 16 个模型的权重入口、原生依赖及运行配置。模型接收点、框、文本或初始视频掩码，运行组件完成预测和计时，公共评分器 `../evaluate.py` 统一计算 mIoU。

最近一次 A100 运行链路检查中，16 个模型通过从头加载权重、实际受限样本推理、导出、公共评分和计时保存；16 个已有评测包均可抽样评分。检查没有重跑全部数据，也不代表不同模型的公开论文指标都能严格对齐。

## 1. 路径与工程结构

本文命令除环境激活和首次进入目录外，均从 `/data/model inference for GPU adaptation` 执行，输入与评测包参数使用相对项目根目录的路径。

```text
model inference for GPU adaptation/
├── dataset/                           # 原始数据；与分类任务共享根目录
└── mask-generation/
    ├── evaluate.py                    # 公共 mIoU 评测函数/CLI
    ├── README.md
    └── lirongfu/                      # 本文件所在目录
        ├── environment/
        ├── mask_runtime/              # 共享模型生命周期、推理和包导出
        ├── sources/                   # 原生依赖
        ├── maintained_sources/        # 带来源的维护版本
        ├── docs/
        ├── tests/
        ├── serve.py
        └── models/
            └── facebook__sam-vit-base/
                ├── inference.py       # 用户命令入口
                ├── inference/
                │   ├── config.json    # 后端、数据集、批次与协议
                │   └── sources.json   # 原生依赖清单
                ├── weights/
                │   └── best_model.pth # 本项目的可移植权重包
                ├── result/
                └── README.md
```

运行时从 `best_model.pth` 解包对应的原生权重和配置。不要单独移动共享运行组件，或将这个包直接作为普通 `state_dict` 加载。模型默认从项目根目录 `dataset/` 读取它已经配置好的测试数据，不会自动用其他模型的数据集替换。

## 2. 环境安装与激活

### 2.1 已有环境：每个新终端执行一次

```bash
# 1、进入迁移后的项目。
cd "/data/model inference for GPU adaptation"

# 2、激活已安装的 Python venv。
source /opt/venvs/mask-eval/bin/activate

# 3、指定 Node.js。部分模型使用 Transformers.js/ONNX。
export PATH="/opt/node-v20.19.5/bin:$PATH"
export MASK_NODE_BINARY=/opt/node-v20.19.5/bin/node

# 4、缓存和解包临时文件放在项目外。
export MODEL_CACHE_ROOT=/data/lirongfu/model-cache/mask
export TMPDIR=/data/lirongfu/runtime-tmp/mask
mkdir -p "$TMPDIR"
source mask-generation/lirongfu/environment/activate.sh

# 5、检查使用的环境、GPU 和主要图像库。
python -c 'import sys, torch, cv2; print(sys.executable); print(torch.__version__); print("CUDA:", torch.cuda.is_available()); print("OpenCV:", cv2.__version__)'
python -m pip check
node --version
```

预期 Python 位于 `/opt/venvs/mask-eval/bin/python`，Node 为 20 或更新版本。当前固定环境为 Python 3.10、PyTorch `2.12.0+cu126`、torchvision `0.27.0+cu126`、transformers `4.42.3`、NumPy `1.26.4`。完整清单见 [mask-eval.txt](environment/mask-eval.txt)。

`environment/activate.sh` 设置离线模式、线程数、CUDA 库搜索位置和缓存；它不安装依赖、不激活 venv。不要跳过第二步，也不要用分类环境运行本任务。GPU 模型仍需要容器暴露 NVIDIA 设备和兼容驱动。

### 2.2 原环境丢失：从已保存备份恢复

仅在 `/opt/venvs/mask-eval` 不存在时执行。环境解压回原 `/opt/venvs`，避免激活脚本内路径不匹配。

```bash
cd /data/lirongfu
ls -lh mask-eval.tar.gz
if [ -e /opt/venvs/mask-eval ]; then
  echo "掩码环境已存在，未执行恢复。"
else
  mkdir -p /opt/venvs
  tar -xzf mask-eval-20261201_161130.tar.gz -C /opt/venvs
fi
```

该备份生成于最近一次运行检查之前，不包含随后补装的无界面 OpenCV；Node 也位于独立的 `/opt/node-v20.19.5`，没有放进 Python 环境压缩包。恢复后确认这两项：

```bash
source /opt/venvs/mask-eval/bin/activate
python -m pip install --force-reinstall --no-deps \
  opencv-python-headless==4.11.0.86 \
  --index-url https://mirrors.aliyun.com/pypi/simple/ --timeout 120 --retries 3
python -c 'import cv2; print(cv2.__version__)'
/opt/node-v20.19.5/bin/node --version
```

如果 Node 目录也丢失，安装到与当前示例一致的位置：

```bash
node_archive=/data/lirongfu/node-v20.19.5-linux-x64.tar.xz
curl --fail --location --retry 3 \
  https://npmmirror.com/mirrors/node/v20.19.5/node-v20.19.5-linux-x64.tar.xz \
  --output "$node_archive"
mkdir -p /opt/node-v20.19.5
tar -xJf "$node_archive" --strip-components=1 -C /opt/node-v20.19.5
/opt/node-v20.19.5/bin/node --version
```

恢复完成后重新执行第 2.1 节。不要把环境可执行文件放在当前 `/data` 挂载盘中：该盘曾出现执行权限和元数据等待问题。环境压缩包和原始数据可继续保存在 `/data`。

### 2.3 需要全新安装时

当前服务器提供 `/data/lirongfu/install_model_environments.sh`，使用阿里云 PyPI 镜像，安装分类与掩码两套环境。已有环境直接激活即可。

```bash
bash /data/lirongfu/install_model_environments.sh

# 只有两套依赖快照已装完、停在 Mamba/Node 阶段才使用：
# bash /data/lirongfu/install_model_environments.sh --resume
```

该辅助脚本位于项目外。安装后仍需确认无界面 OpenCV 可以导入，并执行第 2.1 节的检查。依赖清单、Dockerfile 和环境映射表见 [环境资料](environment/README.md)。安装版本一致不能替代实际推理验证。

## 3. 单模型完整运行：SAM Base 示例

完成环境准备后：

```bash
cd "/data/model inference for GPU adaptation"
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py \
  --device cuda --evaluate
```

执行顺序如下：读取配置和权重包，读取 `dataset/COCO-2017/` 的固定样本与原生点提示，进行预测，记录前向计时，导出 COCO 风格评测包，调用公共评分器计算 mIoU，保存该次运行状态和结果。这里的数据使用 LVIS v1 验证标注与配置对应的 COCO 图片，不能把 `annotations/lvis_v1_val.json` 随意替换为其他标注文件。

也可以用相同功能的环境启动脚本：

```bash
bash mask-generation/lirongfu/environment/run.sh \
  facebook__sam-vit-base --device cuda --evaluate
```

这两种全量运行都会发布模型的 `result/results.json` 和完整计时。正常重跑会生成新的运行编号，保留已有运行包，但会更新顶层汇总和最新包索引。要保留原汇总，请用第 6 节的输出隔离。

## 4. 分开执行推理和评测

### 4.1 仅推理与导出

```bash
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py \
  --device cuda
```

不带 `--evaluate` 时，仍执行预测、包导出和本次计时，但不计算 mIoU。看到“COCO export complete”表示导出完成，不等于评分完成。

### 4.2 公共函数独立评测

```bash
python mask-generation/evaluate.py \
  --run-dir mask-generation/lirongfu/models/facebook__sam-vit-base/result/COCO-2017_facebook__sam-vit-base_coco
```

公共评测不加载权重、不重新推理，只读取包中的标注、预测、协议和哈希。默认会保存包内 `metrics.json`、对应运行结果；完整范围还会更新模型 `result/results.json` 与最新包索引。它不会改变前向计时。

若不想替换模型顶层的结果，但允许包内记录本次评分，可指定结果路径：

```bash
python mask-generation/evaluate.py \
  --run-dir mask-generation/lirongfu/models/facebook__sam-vit-base/result/COCO-2017_facebook__sam-vit-base_coco \
  --output mask-generation/lirongfu/models/facebook__sam-vit-base/result/rescore.json
```

`--output` 不是只读选项；该命令仍会更新包内和对应运行的评测文件。完全不落盘的读法见第 6.2 节。公共 CLI 接受 `--run-dir` 或其别名 `--bundle`，不接受 `--模型名`。

### 4.3 选择历史包

先查看对应模型的索引：

```bash
python -m json.tool mask-generation/lirongfu/models/facebook__sam-vit-base/result/latest.json
```

也可直接查看该模型 `result/COCO-2017_facebook__sam-vit-base_coco/runs/` 中的真实运行编号。将所选目录完整传入 `--run-dir`，即可评分历史预测。参数既可以是包根目录，也可以是其中的 `runs/<真实编号>/` 或 `protocol.json`；不要使用不存在的示例编号。

## 5. 视频、文本与医学模型示例

以下命令沿用各模型原有后端配置，不额外传 `--batch-size`。

```bash
# 视频模型：完整验证视频逐帧传播，初始提示按固定协议读取。
python -u mask-generation/lirongfu/models/facebook__sam2-hiera-large/inference.py \
  --device cuda --evaluate

# 单独评测该视频模型的包。
python mask-generation/evaluate.py \
  --run-dir mask-generation/lirongfu/models/facebook__sam2-hiera-large/result/DAVIS-2017_facebook__sam2-hiera-large_coco

# 文本提示模型：SACo-Gold；全量配置会运行多个公开子集。
python -u mask-generation/lirongfu/models/facebook__sam3/inference.py \
  --device cuda --evaluate

# 医学模型：按照配置选择病例，逐切片和标签提示完成预测。
python -u mask-generation/lirongfu/models/wanglab__medsam-vit-base/inference.py \
  --device cuda --evaluate
```

SAM3 的完整基准配置覆盖多个 Gold 子集，不能把本次单查询运行检查理解成完整基准测试。MedSAM 的最小基准单元是病例，视频模型则是完整视频，不是普通图片 batch。

当前模型与数据/批次对应关系：

| 模型目录 | 数据集目录 | 处理方式/配置提示批次 |
|---|---|---|
| `facebook__sam-vit-base` | `COCO-2017` | SAM 点提示，32 |
| `facebook__sam-vit-large` | `COCO-2017` | SAM 点提示，16 |
| `facebook__sam-vit-huge` | `COCO-2017` | SAM 点提示，8 |
| `Zigeng__SlimSAM-uniform-77` | `SA-1B-val` | SAM 点提示，64 |
| `Xenova__slimsam-77-uniform` | `SA-1B-val` | ONNX 点提示，24 |
| `onnx-community__sam3-tracker-ONNX` | `COCO-2017` | ONNX 点提示，1 |
| `facebook__sam2-hiera-large` | `DAVIS-2017` | 原生视频传播 |
| `facebook__sam2-hiera-tiny` | `DAVIS-2017` | 原生视频传播 |
| `facebook__sam2.1-hiera-large` | `DAVIS-2017` | 原生视频传播 |
| `facebook__sam3.1` | `DAVIS-2017` | 原生视频传播 |
| `yonigozlan__EdgeTAM-hf` | `DAVIS-2017` | 原生视频传播 |
| `OpenIXCLab__SeC-4B` | `SeCVOS` | 原生视频 |
| `facebook__sam3` | `SACo-Gold` | 原生文本提示/完整配置的 Gold 子集 |
| `finegrain__finegrain-box-segmenter` | `finegrain-product-masks-lite` | 原生框提示 |
| `wanglab__medsam-vit-base` | `FLARE22Train` | 病例、切片、标签框提示 |
| `tiiuae__Falcon-Perception` | `PBench` | 原生调度 |

表中数值来自当前 `inference/config.json`，表示提示批次，不是强行统一的图像 batch。无显式批次的后端保持原生策略，CLI 也会拒绝给它们传入 `--batch-size`。所有数据集的划分和提示细节见 [docs/datasets.md](docs/datasets.md)。

## 6. 保留已有结果的执行方式

### 6.1 新推理输出到项目外

```bash
export MASK_RESULT_ROOT=/data/lirongfu/mask-new-results
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py \
  --device cuda --evaluate
unset MASK_RESULT_ROOT
```

新包、日志、计时和指标保存在 `/data/lirongfu/mask-new-results/facebook__sam-vit-base/`。原模型的 `result/` 保持不动。以后评分这个隔离包时，也必须设置同一个 `MASK_RESULT_ROOT`，否则包归属校验会拒绝：

```bash
export MASK_RESULT_ROOT=/data/lirongfu/mask-new-results
python mask-generation/evaluate.py \
  --run-dir ../lirongfu/mask-new-results/facebook__sam-vit-base/COCO-2017_facebook__sam-vit-base_coco
unset MASK_RESULT_ROOT
```

相对路径 `../lirongfu/` 是从项目根目录到同一 `/data` 下工作目录的路径，不是贡献者目录的别名。

### 6.2 只读原包，不保存任何评分文件

保持正常掩码环境，先清除输出覆盖设置，再调用公共函数：

```bash
unset MASK_RESULT_ROOT
python -B - <<'PY'
import importlib.util
import json

spec = importlib.util.spec_from_file_location("mask_score", "mask-generation/evaluate.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
package = "mask-generation/lirongfu/models/facebook__sam-vit-base/result/COCO-2017_facebook__sam-vit-base_coco"
run, protocol, model, records = module.read_coco_bundle(package)
result = module.evaluate(records, output_path=None)
print(json.dumps(result, ensure_ascii=False, indent=2))
PY
```

这会对所选包完整计算指标，仅打印结果，不更新 `metrics.json`、顶层指标、最新索引或计时。全量包仍然可能需要较长计算时间。

## 7. 输出目录与指标含义

以 SAM Base 为例：

```text
models/facebook__sam-vit-base/result/
├── results.json
├── inference_time.json
├── latest.json
├── COCO-2017_facebook__sam-vit-base_coco/
│   ├── inference_output.json        # 完整包的最新运行索引
│   └── runs/<运行编号>/
│       ├── protocol.json            # 模型、数据集、单位、哈希与运行规则
│       ├── annotations/             # COCO 风格真值分片
│       ├── predictions/             # 对应预测分片
│       └── metrics.json             # 评分后生成
└── runs/<运行编号>/
    ├── stdout.log                   # 运行输出和原生后端日志
    ├── status.json                  # 成功/失败、参数与起止时间
    ├── execution_config.json        # 实际使用的模型与批处理配置
    ├── inference_time.json          # 该次运行的前向计时
    └── results.json                 # 该次评分的主指标
```

COCO 风格包是用于本任务的标注/预测/协议封装；公共指标仍是 mIoU，不是 COCO Mask AP。包不复制原图，也不要求旧 `_decoded_images` 图片缓存继续存在。评分会核对相对引用是否位于数据根目录，但不读取这些图片来计算 IoU。

顶层 `results.json` 保存主指标，例如 `{"miou": 0.9}`，其中 `0.9` 表示 90%。终端和包内评测输出还可能有 `units` 与 `mask_pairs`：前者是汇总单元数，后者是处理的记录数，均为计数，不是额外的精度指标。

IoU 是预测与真值掩码交集除以并集。两个空掩码的 IoU 为 1；实例集合按最大 IoU 做一对一匹配，未匹配项计零；视频先按对象平均帧，再跨对象平均；医学和其他任务按包内单位聚合。因此同叫 mIoU，不同模型的数据集、提示与聚合仍需保持各自协议。

计时文件以模型名为键，包含 `total_latency_s`、`sample_count`、`avg_latency_ms`。平均时间为总秒数乘以 1000 除以样本量，仅计前向及必要同步，排除模型加载、数据读取、预处理、包导出和评分。视频计时按处理帧数，点提示按配置的实例、医学按切片/标签提示调用，不能用顶层 `units` 直接代替计时分母；以计时文件记录为准。

## 8. 串行运行与断点

本目录没有旧版 `main.py`。可在完成环境激活后，用下面循环顺序执行 16 个模型，错误会落入日志并继续。

```bash
log_dir="/data/lirongfu/mask-logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$log_dir"
for model_dir in mask-generation/lirongfu/models/*; do
  [ -f "$model_dir/inference.py" ] || continue
  model="${model_dir##*/}"
  echo "开始：$model"
  if (set -o pipefail; python -u "$model_dir/inference.py" \
      --device cuda --evaluate 2>&1 | tee "$log_dir/$model.log"); then
    echo "通过：$model"
  else
    echo "失败，继续下一个模型：$model"
  fi
done
```

这个循环会重新发起每个入口，不会仅因旧 `results.json` 存在就自动跳过。需要将整轮结果隔离时，先设置第 6.1 节的 `MASK_RESULT_ROOT`，结束后清除。

掩码运行器有自己的临时工作目录和签名：相同权重、代码、环境与配置下，重新执行相同命令可以复用保留的断点。配置或环境变化后签名会变化，旧缓存不应混用。成功运行默认清理临时工作目录；失败运行会输出 `Incomplete run; resume files retained at ...`。

需要指定稳定的工作位置时，可使用项目外目录：

```bash
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py \
  --device cuda --evaluate \
  --work-dir /data/lirongfu/mask-work/facebook__sam-vit-base
```

不同模型不要共用同一个工作目录；不要在修改配置后强行复用签名不匹配的目录。`--keep-work` 会让成功后的临时目录也保留，长期运行会增加存储用量。

## 9. 用户图片请求与常驻服务

固定数据集推理按前文执行；自己的图片/提示使用 JSON 请求。以 SAM 点提示为例，准备根目录下的 `request.json`：

```json
{"kind":"image-point","image":"inputs/example.jpg","point":[120,80]}
```

`inputs/example.jpg` 为用户自行提供的图片，点坐标是原图像素 `[x,y]`。请求文件与图片都需要先准备好，然后执行：

```bash
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py \
  --device cuda --request request.json
```

框提示格式是 `{"kind":"image-box","image":"inputs/example.jpg","box":[20,30,180,200]}`；文本格式是 `{"kind":"image-text","image":"inputs/example.jpg","text":"a dog"}`。只能使用该模型支持的输入形式，不是所有模型都同时支持点、框和文本。

视频请求使用 `video-mask`，指定 `frames_dir` 与 `initial_masks_dir`，路径下按 `视频名/帧名` 组织；掩码像素值为对象 ID，帧为 JPG，提示掩码为 PNG。示例：

```json
{"kind":"video-mask","frames_dir":"inputs/video/frames","initial_masks_dir":"inputs/video/initial_masks","videos":["clip01"]}
```

请求模式返回预测，不进行基准评测，不发布固定测试集汇总计时；没有对应真值时不要加 `--evaluate`。连续请求可使用常驻服务：

```bash
python -u mask-generation/lirongfu/serve.py \
  --model facebook__sam-vit-base --device cuda
```

模型加载后，每行输入一个请求 JSON，可增加 `id` 字段。服务通过标准输出返回 JSON，日志走标准错误；不导出基准包、不计算准确率，按 `Ctrl+D` 结束输入。

## 10. 已处理的问题

最近一次隔离小样本复测中，以下三项均已完成推理、评测包导出和公共 mIoU 评分：

| 模型 | 检查结果 |
|---|---|
| `OpenIXCLab__SeC-4B` | 官方仓库顶层包名 `inference` 与当前进程模块名冲突。运行器将官方源码绑定到 `inference` 包名，使相对导入和 Hydra 的 `inference.sam2.configs` 都能解析。 |
| `Xenova__slimsam-77-uniform` | Node 版本探测的 10 秒等待在挂载负载下过短；将探测上限延长到 60 秒。Node 20.19.5 可运行，ONNX 单提示推理通过。 |
| `tiiuae__Falcon-Perception` | 之前测试将首轮 JIT 编译、1930 条数据集准备与实际推理合计限制为 15 分钟。改用项目外持久 Inductor/Triton 缓存并等待首轮编译后，单样本推理与 mIoU 评分通过；该检查未改变模型编译配置。 |

分类任务的 `Vishaltiwari2019__food_classifier_one` 与 `jameslahm__lsnet_b` 也已复测通过，原因和环境修复见[分类 README](../../classification/lirongfu/README.md)。

其他常见情况：

- `libGL.so.1`：无桌面容器使用第 2 节同版本的 `opencv-python-headless`；不要升级整个环境来解决单个共享库问题。
- `Headers is not defined`：检查实际 Node 路径与版本，不能使用 Node 16。
- `Permission denied` 执行 Python：先确认激活的是 `/opt/venvs/mask-eval`，不是挂载盘中的旧 `.venvs`。
- `Evaluation package is outside this model result directory`：检查包归属，隔离输出包需要保留相同的 `MASK_RESULT_ROOT` 设置。
- `Incomplete predictions`、哈希或覆盖范围不匹配：包未完成或文件有变化，不能用不完整预测作为完整结果。
- 运行安静或 GPU 占用低：先查看本次 `stdout.log` 与进程状态；挂载盘读写、权重解包和首次 JIT 编译也会耗时，不能仅据 GPU 利用率断定卡死。
- SSH 断线：不保证交互式命令仍在运行。先检查进程和该次日志；使用稳定终端会话运行长任务，确认旧进程结束后再决定是否复用断点。

查看参数：`python mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py --help`。开发测试、服务 API 与具体模型协议分别见 `tests/`、`mask_runtime/api.py` 和各模型 README。
