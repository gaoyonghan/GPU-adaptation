<!-- current-weights -->
当前部署资产以模型上一级的assets.json为准。下文若记录旧地址，仅用于来源追溯，不是当前运行依赖。发布时保留实际权重、配置、源码及清单注明的嵌套骨干。

# 权重说明

权重与 config 已落在本目录，推理默认读取这里，不依赖软链接或外部挂载：

```text
weights/
├── model.safetensors             2,641,579,364 bytes
├── model.safetensors.sha256      校验文件
├── config.json                              375 bytes
└── README.model_card.md                     173 bytes
```

校验值：

```text
634e6cfe16d5bd9c0689f98b21856d9d98418655a1a982f64bf747dfdf25a8a0  model.safetensors
```

sha256 与 HF 缓存中该文件的 blob 名一致；`sha256sum -c model.safetensors.sha256` 可复核。

来源：Hugging Face `timm/vit_huge_patch14_224_in21k`（Google ViT-H/14，ImageNet-21k，21843 类），经 hf-mirror 分块下载。注意该仓库是旧 timm 命名：`config.json` 中 `architecture` 为 `vit_huge_patch14_224_in21k`，且没有新格式的 `pretrained_cfg` 嵌套字段；`inference/model.py` 会

1. 把架构名映射为 timm 1.0.31 的 `vit_huge_patch14_224`；
2. 从扁平字段（`input_size`/`mean`/`std`/`interpolation`/`crop_pct`/`num_classes` 等）组装 `pretrained_cfg`；
3. 用 `pretrained_cfg_overlay={'file': model.safetensors, 'custom_load': False}` 原样加载。

权重文件本身未做任何改名或转换；`custom_load` 覆盖为 `False`，加载只读本地文件、不联网（`HF_HUB_OFFLINE=1`）。

复现下载命令（单连接可能在大文件中途停住，必要时重试或用 Range 分块）：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_CACHE=/data/lijianxu/hf_cache \
  /data/lijianxu/ascend/JinPeng/env/jinpeng_ife_timm/bin/python -c \
  "from huggingface_hub import snapshot_download; print(snapshot_download('timm/vit_huge_patch14_224_in21k', allow_patterns=['*.safetensors','config.json','README.md']))"
```
