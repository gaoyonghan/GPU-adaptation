## Unified launch interface (2026-11-20)

Activate this model's documented environment first. From the classification task folder:

```bash
cd "/aoss/model inference for GPU adaptation/classification"
python "zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/inference.py" --output-root result/run_002
python evaluate.py --run-dir "zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/result/run_002"
```

With no output option, inference writes model-local `result/run_001`.
`--output-root` and legacy `--output-dir` are aliases; both resolve relative paths against this model folder, regardless of the current working directory. Existing output directories are rejected; select a new name to preserve previous results. Unlike older examples below, command-line relative output paths are no longer terminal-relative. For the public evaluator, relative `--run-dir` remains classification-task-relative; use an absolute path when in doubt.

Inference uses the complete configured native split unless `--max-samples` is explicitly supplied; no mandatory smoke stage is added. The native split can differ by model and is not automatically an independent test set. Inference automatically exports the standard classification scoring bundle; task-root `evaluate.py` scores it separately without another forward pass. A completed subset is not a complete-dataset evaluation. Model loading, preprocessing, numerical settings and timing are preserved.

This update aligns the output interface; it does not claim a new inference or accuracy validation. Model-specific options and environment requirements remain below. No `--phase`, `--prepare-only`, or resume behavior is implied.

---

# swin-tiny-patch4-window7-224-finetuned-plantdisease

## 当前A100共享环境

环境`g01-classification`，持久路径`/data/lijianxu/env/shared/a100-g01-classification`。本环境仅完成单样本推理和独立评分，不代表全量精度/性能验收；旧环境和旧结果保留。

### 激活环境

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd '/aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease'
```

### 完整推理

```bash
python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/weights' --output-dir result/full --dataset-root '/aoss/model inference for GPU adaptation/dataset/plantdisease'
```

结果目录须尚不存在；上例移除了调试样本、batch和workers覆盖，沿用入口默认值。权重、数据、输出路径均可编辑。AFS挂载/data，AOSS挂载/aoss。默认batch的全量稳定性尚未在新环境验证。

### 独立评测

```bash
python -B ../../../evaluate.py --run-dir "$PWD/result/full"
```

评分独立读取推理保存的GT、预测和协议，不重新加载模型。完整数据范围使用入口支持的数据集，迁移数据时修改--dataset-root。

### 进度与验收

终端日志反映进度。先核对本次inference_output.json完成状态、实际样本数、评分输出及无效输出；延时读取本次summary/inference_summary和逐图或batch计时。离线评分不测前向耗时；单图兼容测试不能用于效率排名。完整结果字段和模型特定协议见下方原说明。本轮未更改模型加载、预处理、精度或计时。

<details>
<summary>原运行说明（旧环境和历史记录）</summary>

# gianlab/swin-tiny-patch4-window7-224-finetuned-plantdisease
固定来源revision：40c6d98b4c29bb08f61776895ee0488d039988b0。

## 推理与独立评分
```bash
cd "/aoss/model inference for GPU adaptation"
PY=/data/lijianxu/zehong/env/vision-classification-a100-py311/bin/python
"$PY" classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/inference.py --weights /aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/weights --dataset-root /data/lijianxu/datasets/plantdisease --max-samples 2 --output-dir classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/result/debug
"$PY" classification/evaluate.py --run-dir "/aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/result/debug"
```
默认路径按脚本位置解析；参数相对路径按终端解析。weights/尚未搬入二进制时必须指定--weights。--dataset-root可更换已迁移数据，--output-dir需新目录。/data是AFS挂载，/aoss是AOSS挂载，不假设两端资产已完整复制；环境按../../environment/model_environment.csv使用已有环境，不修改安装包。

batch64、workers8、预热3，--max-samples 2仅调试；--preflight只检查路径，不加载模型。保留旧项目数据选择和标签映射；近似作者seed42划分不能当作独立官方测试集。 

结果保留logits.npy、predictions.csv、独立GT annotations.json、batch_timings.csv、inference_summary.json和模型结构/环境；推理直接生成scoring_bundle/以及inference_output.json，公共评分在包metrics.json和run/evaluation_summary.json输出指标。不重新加载模型即可离线重评。前向Event仅模型调用，外部预处理/H2D/输出裁剪/D2H/保存不计入；端到端为正式迭代至保存，不含加载和预热。

单标签使用已有evaluate.py，以metrics.top1_accuracy为主，0到1表示比例；Top5仅适用时计算。 本轮不全量，测试覆盖见zehong/BATCH2_STATUS.md。

NVIDIA使用CUDA Event与pin_memory，CUDA_VISIBLE_DEVICES选择物理卡；不额外添加AMP。

2026-11-16本轮状态：框架、语法、入口及资产路径存在性通过；未实际推理。


2026-11-17：实际权重及配置已迁入本模型weights/，选定文件已逐文件SHA256核验通过。运行示例改用本目录权重。公共dataset/仍须以本次传输状态complete为准，未完成前不启动全量。此项只说明资产就绪，不代表新的全量推理或精度验收已完成。


</details>

<!-- publication-start -->
## 迁移、资产与运行

本节说明当前可迁移入口；旧服务器绝对地址仅为历史运行位置，不是发布依赖。模型所需文件见 [assets.json](assets.json)，环境见 [environment](../../environment/README.md)。weights 必须包含实际权重、配置和自定义模型源码，不能只下载一个权重文件或复制失效软链接。

模型来源：[gianlab/swin-tiny-patch4-window7-224-finetuned-plantdisease](https://huggingface.co/gianlab/swin-tiny-patch4-window7-224-finetuned-plantdisease)。已记录版本：`40c6d98b4c29bb08f61776895ee0488d039988b0`。

默认资产位置（相对于本模型目录；绝对路径也可通过参数传入）：

| 参数 | 默认位置 | 当前存在 |
| --- | --- | --- |
| --weights | `weights` | 是 |
| --dataset-root | `../../../../dataset/plantdisease` | 是 |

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

日志 /aoss/lijianxu/env_test_retry_20261130/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease.log。推理退出码 2，评分退出码 None。输出 /aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/result/env_test。


## A100 corrected one-sample retest

{'model': 'gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease', 'status': 'passed', 'inference': 0, 'score': 0, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease.cuda12.log'}


## A100 README 空环境复现 20261130

{
  "task": "classification",
  "model": "gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease",
  "status": "passed",
  "detail": {
    "environment": "g01-classification",
    "inference_exit": 0,
    "score_exit": 0,
    "output": "/aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g01-classification-4461d460e30a/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/weights' --dataset-root '/aoss/model inference for GPU adaptation/dataset/plantdisease' --max-samples 1 --batch-size 1 --num-workers 0 --output-root '/aoss/model inference for GPU adaptation/classification/zehong/models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/result/env_test_readme_20261130'"
  }
}
