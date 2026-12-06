# 沐曦 C500 模型评测

收录 **511 个模型、572 项评测成绩**。成绩来自 C500 的既有评测报告。

- [模型及环境总表](models.csv)
- [C500 评测成绩](c500-results.csv)
- [未收录的评测记录](excluded-evaluations.csv)
- [运行依赖说明](RUNNING.md)
- [GitHub 旧目录对照](github-overwrite-review.csv)

| 任务 | 模型数 |
| --- | ---: |
| [classification](classification/README.md) | 291 |
| [depth-estimation](depth-estimation/README.md) | 22 |
| [detection](detection/README.md) | 61 |
| [image-feature-extraction](image-feature-extraction/README.md) | 35 |
| [keypoint-detection](keypoint-detection/README.md) | 5 |
| [mask-generation](mask-generation/README.md) | 13 |
| [segmentation](segmentation/README.md) | 53 |
| [zero-shot-classification](zero-shot-classification/README.md) | 31 |

## 运行一个模型

1. 在沐曦 C500 主机上确认 Docker 和 `mx-smi` 可用。
2. 按[镜像说明](environment/README.md)准备模型对应的镜像，再按[资产说明](dataset/README.md)准备权重、数据及评测配套文件。
3. 打开模型 README，在同一个 Bash 终端逐步执行快速开始。每次运行的预测和指标写到宿主机模型的 `result/mx-full_<UTC 时间戳>/`。
4. 已有成绩可从对应模型的 `result/c500-full-summary.json` 查看。

成绩按原报告的实际数据集和样本范围登记。特征提取覆盖原 A100 固定清单。
