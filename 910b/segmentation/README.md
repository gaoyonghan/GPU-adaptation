# 图像分割 · 昇腾 910B

本目录提供 70 个分割模型的单模型运行说明，涉及 31 个数据目录。模型输入图像及任务所需的文本或提示，输出分割区域。数据集集中放在项目的 `dataset/segmentation/`；权重、推理入口和结果位于各模型目录。

[模型索引](qiuchuangxin/README.md) · [环境说明](qiuchuangxin/environment/README.md)

## 使用顺序

1. 在模型索引中选择模型，打开其 README。
2. 填写项目根目录，加载 CANN 并激活对应环境。
3. 运行单样本检查，确认执行设备、输出和评分状态。
4. 按模型页运行全量推理与评分，核对数据划分、样本数和指标。

各模型的运行参数、精度和评测协议不同，使用对应模型页的命令。

## 目录

```text
segmentation/
  README.md
  qiuchuangxin/
    README.md
    environment/
      README.md
    Model/<模型名>/
      README.md
      inference.py
      evaluate.py
      requirements-npu.txt
      npu_fit.md
      weights/
      result/
```

## 评测与验收约定

模型的 `--stage full` 流程完成推理、评测包导出和评分。评测包位于运行目录的 `coco_bundle/`，包含清单、真实标注和预测；独立评分使用各模型的 `evaluate.py`。

根据模型任务登记二值 IoU 或多类 mIoU，以及区域 Mask AP@[.50:.95]、AP50、AP75。区域 AP 按每图每类合并区域，预测区域分数统一为 1；具体指标解释以模型页和评测包协议为准。

`results.json` 保存评分结果，`environment.json` 保存执行环境，`timing.json` 保存耗时。全量验收需确认 `scope=full`、数据集、划分和样本数一致。计时单位可能是图像、图文查询或体积，应按模型页登记；精度与耗时取自同一次运行。

## 路径与资产

按模型页设置 `PROJECT_ROOT`。项目整体换挂载点只需修改该值；数据独立挂载时设置 `SEG_DATA_ROOT`。模型配置中的相对权重路径按模型目录解析。每次推理使用独立的 `result/run_*` 目录。数据集、权重和本地环境按需单独准备，不要求作为代码仓库内容上传。

## 环境与验证

[环境映射](qiuchuangxin/environment/model_environment.csv) 覆盖全部 70 个模型，按模型页选择已有环境。可选的依赖安装和资产编译步骤见各模型页。已有运行记录不等于干净容器安装验证；更换容器后先自检并运行单样本检查。
