# aimv2-3b-patch14-448

## S5000 复现

验证数据为 ImageNet-1K val，固定数据包为 `imagenet_1k_feature_bundle_1000`，实测样本数为 1000。按[运行环境](../../environment/README.md)中的 `base` 配置激活环境。部署根目录通过 `S5000_ASSET_ROOT` 指定，权重读取对应部署模型的 `weights/`。

```bash
# 从 Git 仓库的 S5000/ 目录执行
source image-feature-extraction/ludongxiao/environment/activate_musa.sh base
MODEL="apple--aimv2-3B-patch14-448"
ASSET_MODEL="$S5000_ASSET_ROOT/image-feature-extraction/ludongxiao/models/$MODEL"
DATASET_ROOT="${S5000_DATASET_ROOT:-$S5000_ASSET_ROOT/dataset}"
MUSA_VISIBLE_DEVICES="$GPU" python "image-feature-extraction/ludongxiao/models/$MODEL/inference.py" \
  --weights "$ASSET_MODEL/weights" --bundle "$DATASET_ROOT/imagenet_1k_feature_bundle_1000" \
  --output-root result/s5000_repeat_001 --batch-size 8 --num-workers 3
```

## 运行环境

本模型使用 `g04-feature4`。新容器首次使用请按[环境部署与挂载说明](../../environment/README.md)解包。部署后在 Bash 中激活：

```bash
source "$HOME/model-envs/a100-g04-feature4/bin/activate"
```

本模型用于比较的输出为 `last_hidden_state`，保存方式见运行目录 evaluation_config.json 的 output 字段。

## 权重与输入

模型来源为 https://huggingface.co/apple/aimv2-3B-patch14-448

在本模型目录准备权重与配置。必要文件包括 `weights/config.json`, `weights/configuration_aimv2.py`, `weights/model.safetensors`, `weights/modeling_aimv2.py`, `weights/preprocessor_config.json`
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/imagenet_1k_feature_bundle_1000` |

### 默认验收子集

复现登记结果时，A100 和 910B 直接使用同一份 `imagenet_1k_feature_bundle_1000`。输入包把原图、样本 ID 和内容指纹绑定在一起，评分器据此逐图配对两端保存的特征。

默认验收集从 ImageNet-1K 验证集的每个类别选取 1 张图片，共 1,000 张。这样既覆盖全部类别，也控制了两端提取、保存和传输完整特征张量的开销。验收指标衡量这批固定样本上的跨设备输出差异。数据版本与抽样规则见 [dataset_manifest.json](inference/data_description/dataset_manifest.json)，每张图对应的源分片、行号和 SHA-256 见输入包中的 `input_manifest.jsonl`。

### 使用自己的图片（可选）

已有默认包时，直接执行下文推理命令。若要比较另一批原图，在模型目录运行一次：

```bash
python prepare_inputs.py --source /path/to/original_images --output /path/to/new_bundle
```

`prepare_inputs.py` 检查图片是否可读，原样复制图片并生成清单。输出路径须位于源目录之外且尚未创建。将生成的同一份包交给两端，各自在推理命令中用 `--bundle` 指向它；缩放与归一化由模型推理入口完成。脚本默认收录全部图片，可选的 `--count N` 按内容哈希、源相对路径排序取前 N 张。用 `--count 1000` 得到的是自定义子集，复现登记结果请使用上面的逐类抽样包。


## 按依赖清单自建环境（可选）

使用 Python 3.10.22、PyTorch `2.6.0+cu124` 及支持 CUDA 12.4 的 NVIDIA 驱动。在模型目录执行以下命令。

```bash
conda create -n model-runtime python=3.10.22 pip -y
conda activate model-runtime
python -m pip install -r requirements.txt
python -m pip check
```

## 跨设备输出比较

在本模型目录执行。两份结果须来自相同权重、输入清单和特征定义。 两个路径分别为 A100 基准 run 和候选设备 run，均须在评分机器上可读。目录内容和组织示例见[任务说明](../../../README.md#两个输入结果目录)。

```bash
python ../../../evaluate.py /path/to/a100/run /path/to/candidate/run --output-root "$PWD/result/comparison_001"
```

公共评分器比较同一样本的特征，指标含余弦相似度和数值误差。准备的数据包与模型特征语义见 assets.json 和 inference/ 中的实现。

## 验收

核对 comparison_summary.json 中 matched_images 等于本次预期样本数、invalid_images 为 0。登记以下逐样本均值与两端耗时。

| 指标 | 读取位置 |
| --- | --- |
| 余弦相似度 | 比较目录 comparison_summary.json → metrics.cosine.mean |
| 绝对 L2 误差 | 同文件 → metrics.l2_error.mean |
| 相对 L2 误差（以 A100 为基准） | 同文件 → metrics.relative_l2.mean |
| 平均前向耗时（ms/图） | 两端各自运行目录 summary.json → performance.forward_mean_ms_per_image |
