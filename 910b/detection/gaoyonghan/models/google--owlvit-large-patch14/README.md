# google--owlvit-large-patch14 昇腾 910B 适配


## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`。Ascend 910B2C、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2 和 Transformers 4.50.0。沿用 TensorFlow CPU 2.15.1 和 TFDS 4.9.4 处理原评测输入。按 Python 3.11 的 TensorFlow Metadata 1.15.0 依赖要求，选择 protobuf 4.25.9。预处理包安装在同级 `npu-owlvit-scenic-cpu-preprocess`，Python 进程自动加载。可用 `OWL_SCENIC_PREPROCESS_ROOT` 覆盖该位置。安装包与模型映射分别登记在共享环境的 `wheels/owlvit-scenic-cpu-preprocess/` 和项目的 `environment/`。

在本模型目录执行以下命令。复跑时为冒烟指定新的空路径。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/google--owlvit-large-patch14
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
python inference.py --phase smoke --output-root result/run_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_smoke"
```

全量使用独立目录。本次核对了 32 个 LVIS TFDS 验证分片和 19,809 图的元数据计数，全量复跑使用下方独立目录。

```bash
python inference.py --phase full --output-root result/run_910b_002
python ../../evaluate.py --run-dir "$PWD/result/run_910b_002"
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 获取 LVIS v1.0 TFDS validation 数据

该入口读取 TFDS 的 LVIS v1.0 validation，共 19,809 张图像。使用 [TensorFlow Datasets LVIS 数据说明](https://www.tensorflow.org/datasets/catalog/lvis)提供的公开构建流程下载并生成本地 TFRecord。

```bash
d="$PWD/dataset/owlvit_scenic_native/tfds"; mkdir -p "$d"
python -m pip install --index-url https://pypi.org/simple tensorflow-datasets==4.9.4
tfds build lvis --data_dir "$d"
```

构建后需保留 `tfds/lvis/1.3.0/` 数据目录。另需 COCO/LVIS annotations source image files 按 TFDS 的下载说明放置。

```text
910b/dataset/owlvit_scenic_native/tfds/lvis/1.3.0/
├── dataset_info.json
├── features.json
└── lvis-validation.tfrecord-*
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-owlvit-scenic-cpu-preprocess`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-owlvit-scenic-cpu-preprocess/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-owlvit-scenic-cpu-preprocess"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-owlvit-scenic-cpu-preprocess.txt"
model_requirements="$PWD/detection/gaoyonghan/models/google--owlvit-large-patch14/requirements.txt"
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

该模型还映射到依赖层 `npu-owlvit-scenic-cpu-preprocess`。模型 `requirements.txt` 通过公开 PyPI 和 PyTorch CPU wheel 源安装专用依赖，入口按映射加载依赖层。

### 3. 下载模型权重

公开模型仓库为 [google/owlvit-large-patch14](https://huggingface.co/google/owlvit-large-patch14)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/google--owlvit-large-patch14/weights/google/owlvit-large-patch14/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/google--owlvit-large-patch14/weights/google/owlvit-large-patch14"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' google/owlvit-large-patch14 main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/google--owlvit-large-patch14/weights/google/owlvit-large-patch14/
├── config.json
├── merges.txt
├── preprocessor_config.json
├── pytorch_model.bin
├── special_tokens_map.json
├── tokenizer_config.json
├── vocab.json
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/google--owlvit-large-patch14"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/google--owlvit-large-patch14/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
