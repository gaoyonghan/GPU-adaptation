# google--owlv2-large-patch14-ensemble 昇腾 910B 适配

推理入口固定使用 `npu:0` 和 FP32，冒烟与全量结果均已生成并通过统一 CPU 评测。

## 复用 AFS 资产

```bash
cd /data/lijianxu/detection/gaoyonghan/models/google--owlv2-large-patch14-ensemble
```

- 环境为 `npu-detection-cann850-py311-torch271`，对应 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。
- 依赖清单在 `requirements.txt`，共享环境清单在 `../../environment/npu-detection-cann850-py311-torch271.txt`，模型映射在 `../../environment/model_environment.csv`。
- 数据集使用相对目录 `../../../../dataset`。LVIS v1 val 标注为 `lvis_v1_val/lvis_v1_val.json.zip`，图像使用 `COCO2017/train2017.zip` 和 `COCO2017/val2017.zip`。冒烟阶段使用已准备的 `lvis_v1_val/train2017_smoke10.zip`，全量阶段使用完整 train2017 压缩包。
- LVIS v1 val 范围为 19,809 张图、244,707 个标注、1,203 类。`evaluate.py` 产出的是项目统一的 COCO bbox 指标，原生评测包的 CPU 评分逻辑仍保留在结果 bundle 中。

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 LVIS v1.0 validation 标注和 COCO 图像

LVIS v1.0 validation 标注和 COCO 2017 val 图像从对应官方数据页公开获取。下载 LVIS 标注 ZIP 到 `910b/dataset/lvis_v1_val/lvis_v1_val.json.zip`，COCO val 图像 ZIP 与其他模型共用 `910b/dataset/COCO2017/val2017.zip`。

```bash
lvis="$PWD/dataset/lvis_v1_val"; coco="$PWD/dataset/COCO2017"
mkdir -p "$lvis" "$coco"
curl -fL --retry 3 https://s3.amazonaws.com/cocodataset.org/lvis/lvis_v1_val.json.zip -o "$lvis/lvis_v1_val.json.zip"
if [[ ! -s "$coco/val2017.zip" ]] || ! unzip -tq "$coco/val2017.zip" >/dev/null; then
  curl -fL --retry 3 https://images.cocodataset.org/zips/val2017.zip -o "$coco/val2017.zip"
fi
unzip -tq "$lvis/lvis_v1_val.json.zip"
```

```text
910b/dataset/lvis_v1_val/lvis_v1_val.json.zip
910b/dataset/COCO2017/val2017.zip
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/google--owlv2-large-patch14-ensemble/requirements.txt"
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
if [[ ! -x "$env_dir/bin/python" ]]; then
  python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
  python3.11 -m venv "$env_dir"
fi
source "$env_dir/bin/activate"
python -m pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu -r "$base_requirements"
python -m pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu -r "$model_requirements"
python -m pip check
python -c 'import torch, torch_npu; assert torch.npu.is_available(); print(torch.__version__, torch_npu.__version__)'
```

### 3. 下载模型权重

公开模型仓库为 [google/owlv2-large-patch14-ensemble](https://huggingface.co/google/owlv2-large-patch14-ensemble)，使用固定提交 `95e26936e865f87db1742128404b3c035d47d89d`。目标目录为 `detection/gaoyonghan/models/google--owlv2-large-patch14-ensemble/weights/google/owlv2-large-patch14-ensemble/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/google--owlv2-large-patch14-ensemble/weights/google/owlv2-large-patch14-ensemble"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' google/owlv2-large-patch14-ensemble 95e26936e865f87db1742128404b3c035d47d89d "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/google--owlv2-large-patch14-ensemble/weights/google/owlv2-large-patch14-ensemble/
├── added_tokens.json
├── config.json
├── merges.txt
├── model.safetensors
├── preprocessor_config.json
├── pytorch_model.bin
├── special_tokens_map.json
├── tokenizer_config.json
├── vocab.json
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/google--owlv2-large-patch14-ensemble"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/google--owlv2-large-patch14-ensemble/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
- 原生命令参数和所需权重版本以 `inference/entrypoint.json` 及 `provenance/` 记录为准。
