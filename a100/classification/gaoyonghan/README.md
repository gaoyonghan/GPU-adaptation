A100 图像分类：推理与评测

以下命令使用已挂载的 AOSS 交付目录。环境压缩包、模型权重和数据集随交付目录提供；GitHub 仓库仅提供代码和环境清单。

## 1. 恢复并激活环境

在与交付环境兼容的 A100 基础镜像中，进入本任务的环境包目录：

```bash
TASK='/mnt/aoss/model inference for GPU adaptation/classification'
cd "$TASK/gaoyonghan/environment"
```

在[模型与环境对照表](environment/README.md)中找到模型，**只执行对应环境的那一行**。新实例先解压再激活；已有该环境时直接激活。解压需要对 `/opt/model-envs/` 有写入权限。

mkdir -p /opt/model-envs

tar -xzf /project/classification/gaoyonghan/environment/e07-environment.tar.gz \
    -C /opt/model-envs
| 环境 | 首次使用：从 AOSS 解压 | 每次使用：激活 |
| --- | --- | --- |
| [e07](environment/README.md#e07) | `tar -xzf e07-environment.tar.gz -C /opt/model-envs` | `source /opt/model-envs/e07/bin/activate` |
| [e24](environment/README.md#e24) | `tar -xzf e24-environment.tar.gz -C /opt/model-envs` | `source /opt/model-envs/e24/bin/activate` |

## 2. 运行推理

将 `<模型目录名>` 替换为对照表中的目录名：

```bash
cd "$TASK/gaoyonghan/models/<模型目录名>"
python inference.py
```

## 3. 运行评测

推理完成后，在同一模型目录执行：

```bash
python "$TASK/evaluate.py" --run-dir "$PWD/result/run_001"
```

默认运行结果保存在 `result/run_001/`；查看该目录下的 `evaluation_summary.json` 可读取Top-1 准确率（`top1_accuracy`）。
