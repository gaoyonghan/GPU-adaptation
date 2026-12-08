<!-- current-weights -->
当前部署资产以模型上一级的assets.json为准。下文若记录旧地址，仅用于来源追溯，不是当前运行依赖。发布时保留实际权重、配置、源码及清单注明的嵌套骨干。

# 权重说明

`best.pt` 为本目录唯一必需权重，已随项目保存，不依赖外部缓存或软链接。

| 文件 | 大小 | sha256 |
| --- | ---: | --- |
| `best.pt` | 见下方校验 | 见下方校验 |
| `config.json` | 189/195 B | 训练时的 ultralytics 元数据（`input_size=224`、`ultralytics_version=8.0.23`） |

校验命令：

```bash
sha256sum -c SHA256SUMS
```

来源与复现下载（hf-mirror，与本目录文件同源）：

```bash
curl -sL --fail -o best.pt https://hf-mirror.com/keremberke/<repo>/resolve/main/best.pt
curl -sL --fail -o config.json https://hf-mirror.com/keremberke/<repo>/resolve/main/config.json
```

其中 `<repo>` 为 `yolov8m-chest-xray-classification` 或 `yolov8m-pokemon-classification`。权重为 Ultralytics 8.0.23 训练产物（`ClassificationModel` 完整 pickle），加载需要 `ultralytics` 包（见 `../../environment`），并需给 `torch.load` 指定 `weights_only=False`；`inference/model.py` 已处理。
