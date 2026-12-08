# histai--SPIDER-skin-model · 昇腾 910B

模型执行图像分类；数据范围、标签协议和指标口径见下文及模型内的适配记录。

[模型索引](../../README.md) · [环境说明](../../environment/README.md) · [分类任务](../../../README.md)

## 1. 填写路径

将 `PROJECT_ROOT` 改为当前容器中包含 `classification/`、`dataset/` 和 `env/` 的项目根目录。项目整体换挂载位置时，只需修改这一项。数据或环境单独挂载时，再修改对应变量。请在同一个 Bash 会话执行各步骤。

```bash
PROJECT_ROOT="/your/mount/lijianxu"
DATA_ROOT="$PROJECT_ROOT/dataset"
ENV_ROOT="$PROJECT_ROOT/env"
MODEL="histai--SPIDER-skin-model"
MODEL_DIR="$PROJECT_ROOT/classification/zehong/models/$MODEL"
ENV_DIR="$ENV_ROOT/shared/npu-m07-classification"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
RESULT_ROOT="$MODEL_DIR/result"
WEIGHTS="$MODEL_DIR/weights"
DATASET_PATH="$DATA_ROOT/SPIDER-skin/SPIDER-skin"
```

`CANN_ENV` 指向当前容器的 CANN 初始化脚本；已有环境直接复用，不需要解包或重新安装。环境及其共享基础环境须保留项目内的相对布局，详见环境说明。

## 2. 加载并激活环境

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate" &&
  python -c 'import torch, torch_npu; assert torch.npu.is_available(); print("NPU devices:", torch.npu.device_count())'
```

## 模型资产与数据协议

模型来源为 https://huggingface.co/histai/SPIDER-skin-model

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/configuration_spider.py`, `weights/model.safetensors`, `weights/modeling_spider.py`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 本页命令使用的位置 |
| --- | --- |
| `--weights` | `$WEIGHTS` |
| `--dataset-root` | `$DATASET_PATH` |
| `--hf-cache` | `weights/.runtime_cache` |

### 测试划分与读取路径

使用 HistAI 发布的 `test` 标签进行全量评测，共 **28,690 个中心图块样本**。评测按每条记录读取中心及周边图块，拼接为 1120 × 1120 输入。[HistAI 数据集说明](https://huggingface.co/datasets/histai/SPIDER-skin)

当前服务器上的数据示例为 `$DATA_ROOT/SPIDER-skin/SPIDER-skin`。图像统一存放在其中的 `images/`，发布方的标签、图块引用和划分字段位于同级 `metadata.json`。

推理默认使用 `test`。程序优先读取模型目录下的 `data_splits/spider-skin/test.json.gz`，其次读取同目录的 `test.json`，两份清单都缺失时从数据根的 `metadata.json` 筛选 `split == "test"`。现有压缩清单已核对与筛选结果逐条一致。

迁移时请复制模型目录中的 `data_splits/` 和完整的 `weights/`（包括隐藏目录 `weights/.runtime_cache/` 中的 Hibou-L 骨干及其缓存链接目标）。数据目录中保留 `images/` 与 `metadata.json` 的相对布局。数据放在其他位置时，给现有推理命令加上 `--dataset-root "/目标机上的/SPIDER-skin/SPIDER-skin"`。



> 数据准备：运行前确认 `DATASET_PATH` 指向原评测协议要求的数据目录。数据存放在其他位置时，修改该变量，并保留原数据划分和目录结构。

## 3. 推理

数据放在其他挂载位置时，在推理命令中使用 `--dataset-root "/path/to/data"` 指向实际数据位置。 权重位于其他位置时可用 `--weights` 指定实际路径。

激活对应环境后，从本模型目录运行。

```bash
mkdir -p "$RESULT_ROOT"
RUN_BASE="$(mktemp -d "$RESULT_ROOT/run_XXXXXX")"
RUN_DIR="$RUN_BASE/inference"
cd "$MODEL_DIR"
python -B inference.py --weights "$WEIGHTS" --dataset-root "$DATASET_PATH" --output-root "$RUN_DIR"
```

示例在模型 result/ 下创建独立运行目录。需要保留结果时，把 `$RUN_DIR` 设置为任意可写位置下尚未创建的目录。完整参数见 `python inference.py --help`。

完整数据推理省略 --max-samples，功能检查可加 --max-samples 1。

## 4. 评分

在本模型目录执行，使用分类任务已有的公共评分器。

```bash
python "$PROJECT_ROOT/classification/evaluate.py" --run-dir "$RUN_DIR"
```

推理输出包含 inference_output.json 和 scoring_bundle。评分结果见 evaluation_summary.json 与评分包内的 metrics.json。
数据划分和标签映射保留模型实现中的协议，具体限制见 assets.json 与 inference/ 内的实现。

## 5. 验收

检查 `inference_output.json` 与 `evaluation_summary.json` 的完成状态，并核对评测样本数符合本次运行范围。评分包的 `metrics.json` 记录Top-1 准确率 `metrics.top1_accuracy`。平均前向耗时取本次推理的 `inference_summary.json` 中 `forward_ms_per_image`，单位为 ms/图。较早的结果目录若只有评分包，需使用带计时代码的新推理结果登记延时。
