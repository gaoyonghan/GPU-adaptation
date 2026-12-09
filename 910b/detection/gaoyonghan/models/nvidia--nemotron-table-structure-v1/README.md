# nvidia/nemotron-table-structure-v1 昇腾 910B 适配


## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`。实际组合为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。 模型依赖列于 `requirements.txt` 和 `inference/environment.json`，映射到 `../../environment/npu-detection-cann850-py311-torch271.txt`。 [Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

从本模型目录运行。数据集默认父目录为 `../../../../dataset`，可用 `MODEL_DATASET_ROOT` 指定其他位置。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/nvidia--nemotron-table-structure-v1
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_smoke"
```


```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

新推理拒绝覆盖已有运行目录。复跑时同时更新推理与评测命令中的目录名。

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 PubTables-1M Structure 测试数据

PubTables-1M 数据由 [Microsoft Table Transformer 项目](https://github.com/microsoft/table-transformer)发布。其 Hugging Face 公开镜像为 [bsmock/pubtables-1m](https://huggingface.co/datasets/bsmock/pubtables-1m)。下载 structure test 图像、标注和 filelist 归档，保存到 `910b/dataset/pubtables_structure_test/`。

```bash
d="$PWD/dataset/pubtables_structure_test"; mkdir -p "$d"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id="bsmock/pubtables-1m", repo_type="dataset", allow_patterns=["PubTables-1M-Structure_Annotations_Test.tar.gz", "PubTables-1M-Structure_Filelists.tar.gz", "PubTables-1M-Structure_Images_Test.tar.gz"], local_dir=sys.argv[1])' "$d"
find "$d" -maxdepth 1 -type f -name 'PubTables-1M-Structure_*.tar.gz' -print
```

```text
910b/dataset/pubtables_structure_test/
├── PubTables-1M-Structure_Annotations_Test.tar.gz
├── PubTables-1M-Structure_Filelists.tar.gz
└── PubTables-1M-Structure_Images_Test.tar.gz
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/nvidia--nemotron-table-structure-v1/requirements.txt"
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

公开模型仓库为 [nvidia/nemotron-table-structure-v1](https://huggingface.co/nvidia/nemotron-table-structure-v1)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/nvidia--nemotron-table-structure-v1/weights/nvidia/nemotron-table-structure-v1/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/nvidia--nemotron-table-structure-v1/weights/nvidia/nemotron-table-structure-v1"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' nvidia/nemotron-table-structure-v1 main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/nvidia--nemotron-table-structure-v1/weights/nvidia/nemotron-table-structure-v1/
├── .gitignore
├── Demo.ipynb
├── LICENSE
├── MANIFEST.in
├── THIRD_PARTY_NOTICES.md
├── config.json
├── example-ocr.json
├── example.png
├── nemotron_table_structure_v1/__init__.py
├── nemotron_table_structure_v1/config.json
├── nemotron_table_structure_v1/model.py
├── nemotron_table_structure_v1/post_processing/__init__.py
├── nemotron_table_structure_v1/post_processing/table_struct_pp.py
├── nemotron_table_structure_v1/post_processing/wbf.py
├── nemotron_table_structure_v1/table_structure_v1.py
├── nemotron_table_structure_v1/utils.py
├── nemotron_table_structure_v1/weights.pth
├── nemotron_table_structure_v1/yolox/__init__.py
├── nemotron_table_structure_v1/yolox/boxes.py
├── nemotron_table_structure_v1/yolox/darknet.py
├── nemotron_table_structure_v1/yolox/network_blocks.py
├── nemotron_table_structure_v1/yolox/yolo_fpn.py
├── nemotron_table_structure_v1/yolox/yolo_head.py
├── nemotron_table_structure_v1/yolox/yolo_pafpn.py
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/nvidia--nemotron-table-structure-v1"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/nvidia--nemotron-table-structure-v1/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
- `--prepare-only` 转换已有原生运行结果，不执行模型推理。
