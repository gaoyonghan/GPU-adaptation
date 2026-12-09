# nvidia/nemotron-page-elements-v3 昇腾 910B 适配


## 复用 AFS 资产

复用 `npu-detection-cann850-py311-torch271`。实际组合为 CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。模型运行依赖见 `requirements.txt` 及 `../../environment/model_environment.csv`。 [Ascend 官方兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) · [目录参考](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

从模型目录运行。数据根默认解析为 `../../../../dataset`，也可用 `MODEL_DATASET_ROOT` 指定。复跑时在推理和评测命令中同时换用新的输出目录名。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
cd /data/lijianxu/detection/gaoyonghan/models/nvidia--nemotron-page-elements-v3
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export OMP_NUM_THREADS=4
python inference.py --phase smoke --output-root result/run_smoke_002
python ../../evaluate.py --run-dir "$PWD/result/run_smoke_002"
```


```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../evaluate.py --run-dir "$PWD/result/run_910b_001"
```

## 无 AFS 的 Ascend 910B 推理复现

以下步骤从用户本地检出的 GitHub `910b/` 顶层目录执行。`/path/to/GPU-adaptation/910b` 表示用户本地检出仓库中的 `910b/` 路径。

```bash
cd /path/to/GPU-adaptation/910b
```

### 1. 下载 DocLayNet 和 InfoDet 测试数据

DocLayNet core 是约 28 GiB 的完整归档，下载地址和保存格式见 [DocLayNet 官方测试集说明](../cmarkea--detr-layout-detection/README.md)。将原始 ZIP 保存到 `910b/dataset/doclaynet_test/DocLayNet_core.zip`。

InfoDet 公开数据集许可为 CC BY-NC 4.0。通过 [InfoDet/InfoDet](https://huggingface.co/datasets/InfoDet/InfoDet) 获取公开 test 文件，并遵守非商业使用条款。保存到 `910b/dataset/infodet_public_preview/test/`。

```bash
d="$PWD/dataset/infodet_public_preview"; mkdir -p "$d"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id="InfoDet/InfoDet", repo_type="dataset", allow_patterns=["test/**", "test_image_names.json"], local_dir=sys.argv[1])' "$d"
test -s "$d/test/annotations_chart_infographic.json"
test -d "$d/test/images"
```

```text
910b/dataset/doclaynet_test/DocLayNet_core.zip
910b/dataset/infodet_public_preview/test/
├── annotations_chart_infographic.json
└── images/*.jpg
```
### 2. 创建或激活共享环境

该模型映射到 `npu-detection-cann850-py311-torch271`，环境目录为 `910b/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271/`。硬件条件为 Ascend 910B/910B2C、CANN 8.5.0、x86_64，Python 3.11.17。该共享目录按 `detection/gaoyonghan/environment/model_environment.csv` 与同一环境组模型共用。以下命令在同一个 Bash 会话执行。

```bash
env_dir="$PWD/env/gaoyonghan/detection/npu-detection-cann850-py311-torch271"
base_requirements="$PWD/detection/gaoyonghan/environment/npu-detection-cann850-py311-torch271.txt"
model_requirements="$PWD/detection/gaoyonghan/models/nvidia--nemotron-page-elements-v3/requirements.txt"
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

公开模型仓库为 [nvidia/nemotron-page-elements-v3](https://huggingface.co/nvidia/nemotron-page-elements-v3)，使用模型仓库的 `main` 分支。目标目录为 `detection/gaoyonghan/models/nvidia--nemotron-page-elements-v3/weights/nvidia/nemotron-page-elements-v3/`，Hub 客户端按仓库文件路径保留子目录和大小写。

```bash
weights="$PWD/detection/gaoyonghan/models/nvidia--nemotron-page-elements-v3/weights/nvidia/nemotron-page-elements-v3"
mkdir -p "$weights"
python -m pip install --index-url https://pypi.org/simple huggingface_hub
python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' nvidia/nemotron-page-elements-v3 main "$weights"
find "$weights" -type f -printf '%P\n' | sort | head -80
```

```text
910b/detection/gaoyonghan/models/nvidia--nemotron-page-elements-v3/weights/nvidia/nemotron-page-elements-v3/
├── .gitignore
├── Demo.ipynb
├── LICENSE
├── MANIFEST.in
├── THIRD_PARTY_NOTICES.md
├── example.png
├── nemotron_page_elements_v3/config.json
├── nemotron_page_elements_v3/model.py
├── nemotron_page_elements_v3/page_element_v3.py
├── nemotron_page_elements_v3/post_processing/__init__.py
├── nemotron_page_elements_v3/post_processing/page_elt_pp.py
├── nemotron_page_elements_v3/post_processing/text_pp.py
├── nemotron_page_elements_v3/post_processing/wbf.py
├── nemotron_page_elements_v3/utils.py
├── nemotron_page_elements_v3/weights.pth
├── nemotron_page_elements_v3/yolox/boxes.py
├── nemotron_page_elements_v3/yolox/darknet.py
├── nemotron_page_elements_v3/yolox/network_blocks.py
├── nemotron_page_elements_v3/yolox/yolo_fpn.py
├── nemotron_page_elements_v3/yolox/yolo_head.py
├── nemotron_page_elements_v3/yolox/yolo_pafpn.py
├── nemotron_page_elements_v3/yolox/yolox.py
├── pyproject.toml
├── setup.py
```

### 4. 运行推理和评测

下列命令在同一已激活的 Bash 会话中执行。冒烟使用 10 张图像，全量使用入口定义的完整数据划分。每次复跑请同时更换推理和评测命令中的运行目录。

```bash
cd "$PWD/detection/gaoyonghan/models/nvidia--nemotron-page-elements-v3"
export MODEL_DATASET_ROOT="$PWD/../../../../dataset"
python inference.py --phase smoke --output-root result/run_no_afs_smoke
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_smoke"
python inference.py --phase full --output-root result/run_no_afs_full
python ../../evaluate.py --run-dir "$PWD/result/run_no_afs_full"
```

推理输出、状态文件和评测摘要保存在 `detection/gaoyonghan/models/nvidia--nemotron-page-elements-v3/result/run_no_afs_smoke/` 与 `result/run_no_afs_full/`。

## 推理入口

- `--show-command` 打印当前模型保留的原生命令，不启动推理。
