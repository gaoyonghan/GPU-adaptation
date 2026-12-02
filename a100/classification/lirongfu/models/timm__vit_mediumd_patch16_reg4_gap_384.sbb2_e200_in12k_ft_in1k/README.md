# timm/vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k

[模型主页](https://huggingface.co/timm/vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k) · [环境](../../environment/README.md) · [公共运行说明](../../README.md)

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
| 数据集 | [ImageNet-1K，validation，50,000张](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) |
| 目录 | `dataset/imagenet_1k_val/` |
| 划分 | ImageNet-1K validation，50,000 张，原类别顺序 |
| 样本范围 | 50000 |
| 年份 | 2012（ILSVRC2012 数据版本） |
| 默认批次 | 64 |

ILSVRC2012 的 1000 类、50000 张验证集用于通用视觉分类骨干比较；九个模型复用相同图像和类别顺序。

历史核查记录为官方数据/协议匹配；此次只保持该记录，不重新背书当前官方数值。

## 推理与评分

从项目根目录执行，先激活任务 Python 环境：

```bash
source /opt/venvs/classification-eval/bin/activate
source classification/lirongfu/environment/activate.sh
python classification/lirongfu/models/timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k/inference.py --device cuda
python classification/evaluate.py --run-dir classification/lirongfu/models/timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k/result/imagenet_1k_val_timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k_imagenet
```

推理命令导出预测包和计时；添加 `--evaluate` 可在同一次运行中评分。历史运行可通过包内 `runs/<运行编号>/` 选择。

权重在 `weights/best_model.pth`，配置和源码清单在 `inference/`。输出保存在本模型 `result/`：运行日志与前向计时位于 `runs/`，标注、预测、协议和包内指标位于 `imagenet_1k_val_timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k_imagenet/`。全量 `--evaluate` 成功后还会更新 `results.json` 和 `inference_time.json`。

主指标为 Top-1 Accuracy。类别映射及样本排除规则见[数据协议](../../docs/datasets.md)；其他指标由公共评分器按包内信息计算。

单张图片可以直接预测：

```bash
python classification/lirongfu/models/timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k/inference.py --image dataset/example.jpg --device cuda
```

将示例路径替换为实际图片。单图运行不需要基准数据，也不更新完整评测计时。
