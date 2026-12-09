# RADIO

## S5000 复现

验证数据为 ImageNet-1K val，固定数据包为 `imagenet_1k_feature_bundle_1000`，实测样本数为 1000。按[运行环境](../../environment/README.md)中的 `base` 配置激活环境。部署根目录通过 `S5000_ASSET_ROOT` 指定，权重读取对应部署模型的 `weights/`。

```bash
# 从 Git 仓库的 S5000/ 目录执行
source image-feature-extraction/ludongxiao/environment/activate_musa.sh base
MODEL="nvidia--RADIO"
ASSET_MODEL="$S5000_ASSET_ROOT/image-feature-extraction/ludongxiao/models/$MODEL"
DATASET_ROOT="${S5000_DATASET_ROOT:-$S5000_ASSET_ROOT/dataset}"
MUSA_VISIBLE_DEVICES="$GPU" python "image-feature-extraction/ludongxiao/models/$MODEL/inference.py" \
  --weights "$ASSET_MODEL/weights" --bundle "$DATASET_ROOT/imagenet_1k_feature_bundle_1000" \
  --output-root result/s5000_repeat_001 --batch-size 16 --num-workers 3
```

## 运行环境

本模型使用 `g04-feature4`。新容器首次使用请按[环境部署与挂载说明](../../environment/README.md)解包。部署后在 Bash 中激活：

```bash
source "$HOME/model-envs/a100-g04-feature4/bin/activate"
```

本模型用于比较的输出为 `spatial_features`，保存方式见运行目录 evaluation_config.json 的 output 字段。

## 权重与输入

模型来源为 https://huggingface.co/nvidia/RADIO

在本模型目录准备权重与配置。必要文件包括 `weights/adaptor_base.py`, `weights/adaptor_generic.py`, `weights/adaptor_mlp.py`, `weights/adaptor_registry.py`, `weights/cls_token.py`, `weights/common.py`, `weights/config.json`, `weights/enable_cpe_support.py`, `weights/enable_spectral_reparam.py`, `weights/eradio_model.py`, `weights/extra_timm_models.py`, `weights/hf_model.py`, `weights/input_conditioner.py`, `weights/model.py`, `weights/model.safetensors`, `weights/open_clip_adaptor.py`，其余文件见 assets.json。
权重、数据与运行结果单独准备，完整资产信息见 [assets.json](assets.json)。

| 输入参数 | 模型目录下的默认位置 |
| --- | --- |
| `--weights` | `weights` |
| `--bundle` | `../../../../dataset/imagenet_1k_feature_bundle_1000` |

**评测样本。** 从 ImageNet-1K 验证集每类取 1 张，共 1,000 张。这样覆盖全部类别，也控制了两端提取、保存和传输特征的开销。复现时两端使用包内同一份 `input_manifest.jsonl`。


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
