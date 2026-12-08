<!-- current-weights -->
当前部署资产以模型上一级的assets.json为准。下文若记录旧地址，仅用于来源追溯，不是当前运行依赖。发布时保留实际权重、配置、源码及清单注明的嵌套骨干。

# 权重说明

权重与 config 已落在本目录，推理默认读取这里，不依赖软链接或外部挂载：

```text
weights/
├── model.safetensors   273,042,230 bytes
├── config.json             570 bytes
└── SHA256SUMS
```

校验值：

```text
a619aed743e00eaf0ca3421ba53e8322ea3ae942fca8cfbd6b155285f30666bb  model.safetensors
c83bc0a536b90a3f96dd8c2f6c2ebe3f0922a066e5efb5362dd12dc73279ae85  config.json
```

来源：Hugging Face `timm/resnetv2_50x1_bit.goog_in21k`（BiT-M，ImageNet-21k，21843 类），经 hf-mirror 下载，snapshot `28dc27a546380665e285a3aeb0ee1e0b4ea45097`。`model.safetensors` 的 sha256 与 HF 缓存 blob 名一致，可用 `sha256sum -c SHA256SUMS` 校验。

复现下载命令：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_CACHE=/data/lijianxu/hf_cache \
  /data/lijianxu/ascend/JinPeng/env/jinpeng_ife_timm/bin/python -c \
  "from huggingface_hub import snapshot_download; print(snapshot_download('timm/resnetv2_50x1_bit.goog_in21k', allow_patterns=['*.safetensors','config.json','README.md']))"
```

加载时 `custom_load` 由 `inference/model.py` 覆盖为 `False`，只读本地文件，不联网（`HF_HUB_OFFLINE=1`）。
