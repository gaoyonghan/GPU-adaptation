# S5000 图像特征提取环境

使用 S5000 已验证的 MUSA 5.2 环境。`S5000_FEATURE_ENV_ROOT` 指向环境目录，默认读取 `$S5000_ASSET_ROOT/image-feature-extraction/ludongxiao/environment`。按 [model_environment.csv](model_environment.csv) 中的 `environment` 列选择配置，在 Bash 中激活。

| 配置 | Python | 依赖 |
| --- | --- | --- |
| `base` | 3.10.12 | `.venv-musa52`，[基础锁文件](musa52-requirements.lock) |
| `classic` | 3.10.12 | 基础环境及 `wave2-classic/`，[依赖版本](wave2-classic.txt) |
| `modern` | 3.10.12 | 基础环境及 `wave2-modern/`，[依赖版本](wave2-modern.txt) |
| `geo` | 3.12.16 | `S5000_GEO_ENV` 指向的环境及 `wave2-geo/`，[附加依赖](wave2-geo.txt) |

从 `S5000/` 激活环境并检查设备。切换配置时使用新的 Bash 会话。

```bash
source image-feature-extraction/ludongxiao/environment/activate_musa.sh base
MUSA_VISIBLE_DEVICES="$GPU" python -c 'import torch, torch_musa; assert torch.musa.is_available(); print(torch.musa.get_device_name(0))'
```

如需重建，使用对应 Python 版本的 MUSA 5.2 发行包。实测环境中 `torch`、`torch_musa` 均为 `2.11.0.post2+musa5.2.0`，`torchvision` 为 `0.26.0.post2+musa5.2.0`。在基础环境中安装锁文件对应版本。经典和现代配置用相同 Python 将对应清单安装到覆盖目录。地理空间配置使用 Python 3.12 的 MUSA 发行包、Rasterio 1.4.4、GDAL 和上表的附加依赖。模型目录中的 `requirements.txt` 记录源平台依赖。

运行命令、数据位置和评测方式见[特征提取说明](../../README.md)。
