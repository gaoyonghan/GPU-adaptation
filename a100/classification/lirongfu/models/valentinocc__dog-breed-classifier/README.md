# valentinocc/dog-breed-classifier

[模型主页](https://huggingface.co/valentinocc/dog-breed-classifier) · [环境](../../environment/README.md) · [公共运行说明](../../README.md)

## 环境恢复与激活

以下命令从项目根目录执行。首次部署，或 `/opt/venvs` 中该环境丢失时，先运行恢复器；它校验本目录的压缩包并解压到 `/opt/venvs`，目标环境已存在时会跳过，不会覆盖。

```bash
cd classification/lirongfu
/usr/bin/python3.10 environment/activate_venv.py venv
cd ../..
```

恢复器只解压然后退出，不会激活当前终端。每个新终端都要执行以下激活命令，随后再运行本 README 后面的模型命令：

```bash
source /opt/venvs/classification-eval/bin/activate
source /opt/venvs/classification-eval/bin/activate
source classification/lirongfu/environment/activate.sh
```

当前模型的推理包和指标保存在 `result/`；恢复环境不会改动模型权重、数据集或既有结果。完整环境说明见[环境 README](../../environment/README.md)。



## 数据与配置

| 项目 | 设置 |
|---|---|
| 数据集 | [RMASD/stanford-dogs](https://huggingface.co/datasets/RMASD/stanford-dogs) |
| 目录 | `dataset/stanford_dogs/` |
| 划分 | test |
| 样本范围 | 8580 |
| 年份 | 2011（Stanford Dogs 原始论文） |
| 默认批次 | 64 |

细粒度犬种标签与犬种分类模型对应；使用标准test的8580张，保持原犬种ID映射。

采用同任务公开替代数据；分数不能标作该模型官方测试结果复现。

## 推理与评分

从项目根目录执行，先激活任务 Python 环境：

```bash
source /opt/venvs/classification-eval/bin/activate
source classification/lirongfu/environment/activate.sh
python classification/lirongfu/models/valentinocc__dog-breed-classifier/inference.py --device cuda
python classification/evaluate.py --run-dir classification/lirongfu/models/valentinocc__dog-breed-classifier/result/stanford_dogs_valentinocc__dog-breed-classifier_imagenet
```

推理命令导出预测包和计时；添加 `--evaluate` 可在同一次运行中评分。历史运行可通过包内 `runs/<运行编号>/` 选择。

权重在 `weights/best_model.pth`，配置和源码清单在 `inference/`。输出保存在本模型 `result/`：运行日志与前向计时位于 `runs/`，标注、预测、协议和包内指标位于 `stanford_dogs_valentinocc__dog-breed-classifier_imagenet/`。全量 `--evaluate` 成功后还会更新 `results.json` 和 `inference_time.json`。

主指标为 Top-1 Accuracy。类别映射及样本排除规则见[数据协议](../../docs/datasets.md)；其他指标由公共评分器按包内信息计算。

单张图片可以直接预测：

```bash
python classification/lirongfu/models/valentinocc__dog-breed-classifier/inference.py --image dataset/example.jpg --device cuda
```

将示例路径替换为实际图片。单图运行不需要基准数据，也不更新完整评测计时。
