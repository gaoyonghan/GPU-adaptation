# vit_tiny_patch16_224.augreg_in21k

真实模型为`timm/vit_tiny_patch16_224.augreg_in21k`，保留21,843类分类头；不加载`augreg_in21k_ft_in1k`权重。官方模型卡：https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k 。权重、官方配置和来源版本在weights/；官方timm预处理由模型配置解析，不新增AMP或固定半精度。

## 环境与运行

复用现有A100共享环境g01-classification，不新增环境或修改其依赖。

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k'
CUDA_VISIBLE_DEVICES=0 python -B inference.py --weights weights --dataset-root '/aoss/model inference for GPU adaptation/dataset/ILSVRC___imagenet-1k' --output-root result/full
python -B ../../../evaluate.py --run-dir "$PWD/result/full"
```

完整运行省略--max-samples。已有结果目录不覆盖，重复运行需新名称。权重与数据路径可通过参数修改；AFS挂载/data，AOSS挂载/aoss。相对输入输出路径按模型目录解析。

## 数据集与准确率含义

复用公共dataset/ILSVRC___imagenet-1k中的完整ImageNet-1K validation（50,000图），不复制一份到模型目录。现有21K相关压缩包未确认完整且不是现成独立验证集，不能宣称已具备官方21K评测集。

本项目采用替代评测：用timm自带`ImageNetInfo('imagenet-1k')`和`ImageNetInfo('imagenet-21k-goog')`的官方WordNet synset顺序，将1K GT索引映射到21K分类头的对应索引；1,000个GT synset逐一映射且不静默过滤。官方21K-Goog表缺少1K类别n04399382（teddy bear）；该类别仅作为GT额外类别保存，其图像仍参与评分且必计错误，不增加模型输出、不改logits。协议记录unsupported_gt_synsets。模型仍输出并排名全部21,843类，不截取1K logits、不重训分类头。annotations.json记录映射后的独立GT，协议注明映射口径，公共evaluate.py保持不变。

这是“21K预训练分类器在ImageNet-1K验证图像上的21K类别空间评分”，不是原生ImageNet-21K准确率，不是1K微调版成绩，也不保证验证图像与21K训练数据独立。不得与官方1K微调准确率直接作达标比较。若后续取得合规21K独立测试集及其精确标签表，应另建运行配置并重新评测。

## 输出与计时

result/<run>/保存完整logits.npy、predictions.csv、batch_timings.csv、inference_summary.json、环境与结构；scoring_bundle/保存annotations.json、predictions.json、protocol.json，公共评分器在该包生成metrics.json。Top1等精度是0到1比例，展示百分比时乘100。

forward_seconds为正式batch模型调用的设备Event总秒数，forward_ms_per_image为按实际图数均摊的毫秒；end_to_end_seconds为正式迭代和预测/CSV写入耗时，不含模型加载、预热和离线评分。batch默认64、workers8、warmup3，参数可改；单样本功能验证不能作为吞吐量验收。

本项目验证状态见../../environment/model_environment.csv；本次调试输出使用result/compat_g01_in21k_20261122，未运行50,000图全量验收。

<!-- publication-start -->
## 迁移、资产与运行

本节说明当前可迁移入口；旧服务器绝对地址仅为历史运行位置，不是发布依赖。模型所需文件见 [assets.json](assets.json)，环境见 [environment](../../environment/README.md)。weights 必须包含实际权重、配置和自定义模型源码，不能只下载一个权重文件或复制失效软链接。

模型来源：[timm/vit_tiny_patch16_224.augreg_in21k](https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k)。未明确固定的权重版本已在资产清单标记，不能宣称固定版本复现。

默认资产位置（相对于本模型目录；绝对路径也可通过参数传入）：

| 参数 | 默认位置 | 当前存在 |
| --- | --- | --- |
| --weights | `weights` | 是 |
| --dataset-root | `../../../../dataset/ILSVRC___imagenet-1k` | 是 |

先按 environment 安装并激活对应平台环境，再在本模型目录执行：

```bash
python -B inference.py --output-root result/run_002
python -B ../../../evaluate.py --run-dir "$PWD/result/run_002"
```

省略 `--max-samples` 为完整声明数据划分；需要小样本调试且入口支持时可指定该参数。输出目录必须使用新名称。输入参数与数据划分不因本轮路径整理改变。

本轮只完成当前根目录的路径整理和静态检查，换根目录实测及全量评测另行记录，不能把历史结果视为本轮新结果。
<!-- publication-end -->

<!-- asset-supplement-start -->
### 完整资产与来源

本模型的必要文件和可编辑路径以 `assets.json` 为准。主权重之外的骨干、文本塔及pipeline组件必须一并准备。目录中的旧服务器地址仅作历史追溯，不应作为迁移后的必需路径。未明确记录的原始来源或commit保留待确认；这与已有本地权重是否能加载是两件事。
<!-- asset-supplement-end -->


## A100 空环境单样本验证

状态 install_failed。

安装日志 /aoss/lijianxu/env_test_20261129/3.10.21-fd82ab7f07e4.install.log，退出码 2。


## A100 空环境单样本验证

状态 test_failed。

日志 /aoss/lijianxu/env_test_retry_20261130/timm--vit_tiny_patch16_224.augreg_in21k.log。推理退出码 2，评分退出码 None。输出 /aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k/result/env_test。


## A100 corrected one-sample retest

{'model': 'timm--vit_tiny_patch16_224.augreg_in21k', 'status': 'passed', 'inference': 0, 'score': 0, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/timm--vit_tiny_patch16_224.augreg_in21k.cuda12.log'}


## A100 README 空环境复现 20261130

{
  "task": "classification",
  "model": "timm--vit_tiny_patch16_224.augreg_in21k",
  "status": "passed",
  "detail": {
    "environment": "g01-classification",
    "inference_exit": 0,
    "score_exit": 0,
    "output": "/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/timm--vit_tiny_patch16_224.augreg_in21k.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g01-classification-4461d460e30a/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k/weights' --dataset-root '/aoss/model inference for GPU adaptation/dataset/ILSVRC___imagenet-1k' --max-samples 1 --batch-size 1 --num-workers 0 --warmup-steps 0 --output-root '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k/result/env_test_readme_20261130'"
  }
}
