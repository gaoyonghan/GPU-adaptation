# gaoyonghan · 910B 环境复用

[模型索引](../README.md) · [分类任务](../../README.md) · [环境映射](model_environment.csv)

优先复用项目中已经安装并完成路径迁移修复的本地环境。以下命令不安装包，不使用环境压缩包。

## 填写并激活已有环境

```bash
PROJECT_ROOT="/your/mount/lijianxu"
ENV_ROOT="$PROJECT_ROOT/env"
ENV_DIR="$ENV_ROOT/gaoyonghan/classification/npu-e07"
CANN_ENV="/usr/local/Ascend/cann-8.5.0/set_env.sh"
```

```bash
source "$CANN_ENV" &&
  source "$ENV_DIR/bin/activate" &&
  python -c 'import torch, torch_npu; assert torch.npu.is_available(); print("NPU devices:", torch.npu.device_count())'
```

可用环境：

- `$ENV_ROOT/gaoyonghan/classification/npu-e07`
- `$ENV_ROOT/gaoyonghan/classification/npu-e24`

以模型 README 或映射表为准选择环境。`CANN_ENV` 由容器中的 CANN 安装位置决定，已有环境使用 CANN 8.5.0。NPU 设备、驱动与 CANN 必须在新容器中可用。

## 更换挂载位置

保留 `env/` 内各环境与共享基础环境的相对布局，整体挂载项目后修改 `PROJECT_ROOT` 即可。Bash 激活脚本按自身位置确定环境前缀，解释器和入口脚本已完成路径迁移修复。单独复制一个 venv 而丢弃它依赖的共享基础环境不属于整体迁移；基础环境也需要保留。

环境归档若产生于路径修复之前，不保证具备此能力；本页复用的是当前已修复的目录。不要以重装或升级依赖作为正常激活步骤。依赖清单用于核对版本，不能代替 NPU 可用性检查。

`npu-e07` 的 OpenCV 运行库位于 `$VIRTUAL_ENV/lib/opencv-runtime`；Bombek1 复用共享 PEFT，FairFace 使用模型内冻结源码。完整依赖信息仍见模型的 `requirements.txt` 和 `inference/environment.json`。
