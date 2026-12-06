## Unified launch interface (2026-11-20)

Activate this model's documented environment first. From the classification task folder:

```bash
cd "/aoss/model inference for GPU adaptation/classification"
python "zehong/models/dima806--chest_xray_pneumonia_detection/inference.py" --output-root result/run_002
python evaluate.py --run-dir "zehong/models/dima806--chest_xray_pneumonia_detection/result/run_002"
```

With no output option, inference writes model-local `result/run_001`.
`--output-root` and legacy `--output-dir` are aliases; both resolve relative paths against this model folder, regardless of the current working directory. Existing output directories are rejected; select a new name to preserve previous results. Unlike older examples below, command-line relative output paths are no longer terminal-relative. For the public evaluator, relative `--run-dir` remains classification-task-relative; use an absolute path when in doubt.

Inference uses the complete configured native split unless `--max-samples` is explicitly supplied; no mandatory smoke stage is added. The native split can differ by model and is not automatically an independent test set. Inference automatically exports the standard classification scoring bundle; task-root `evaluate.py` scores it separately without another forward pass. A completed subset is not a complete-dataset evaluation. Model loading, preprocessing, numerical settings and timing are preserved.

This update aligns the output interface; it does not claim a new inference or accuracy validation. Model-specific options and environment requirements remain below. No `--phase`, `--prepare-only`, or resume behavior is implied.

---

# chest_xray_pneumonia_detection

## 当前A100共享环境

环境`g01-classification`，持久路径`/data/lijianxu/env/shared/a100-g01-classification`。本环境仅完成单样本推理和独立评分，不代表全量精度/性能验收；旧环境和旧结果保留。

### 激活环境

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd '/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection'
```

### 完整推理

```bash
python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/weights' --output-dir result/full --dataset-root '/aoss/model inference for GPU adaptation/dataset/chest_xray_pneumonia'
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

# dima806/chest_xray_pneumonia_detection
来源revision：88ed5e734541f070860c5c0f5680bcbaa8b68908。

## 运行
```bash
cd "/aoss/model inference for GPU adaptation"
PY=/data/lijianxu/zehong/env/vision-classification-a100-py311/bin/python
"$PY" classification/zehong/models/dima806--chest_xray_pneumonia_detection/inference.py --weights /aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/weights --dataset-root /data/lijianxu/datasets/chest_xray_pneumonia --max-samples 2 --output-dir classification/zehong/models/dima806--chest_xray_pneumonia_detection/result/debug
"$PY" classification/evaluate.py --run-dir "/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/result/debug"
```
本次提交优先代码完整，weights/暂保留来源说明；--weights、--dataset-root、--output-dir均可修改。默认权重为模型weights/，默认数据为工作根dataset/chest_xray_pneumonia，默认路径按脚本位置解析，命令行相对路径按终端目录解析。`/data`为AFS挂载，`/aoss`为AOSS挂载；迁移时核对资产再改路径，不创建软链接。

## 协议和参数
作者原划分未公开；保留历史过采样和seed42近似划分、torchvision验证transform，不能当作独立官方测试集。

batch64、workers8、预热10；--max-samples 2仅调试，不代表完整评测；--preflight仅检查路径，不加载模型。保留加载器dtype，不额外启用AMP；HQQ按原方案FP16。HF使用官方processor，胸片与衣物保留作者验证transform。用CUDA_VISIBLE_DEVICES选NVIDIA物理卡，进程内cuda:0；910B容器逻辑npu:0。不要锁定CPU指令分支。

## 输出及验收
result/<run>/保留logits.npy、predictions.csv、独立GT annotations.json、batch_timings.csv、inference_summary.json、环境和模型结构。前向Event仅包围模型调用，预处理/H2D/D2H/写盘不在前向中；端到端包含正式数据迭代至保存，不含模型加载和预热。批量均摊延迟不是单请求延迟。GT与预测在推理结束后组织为scoring_bundle/annotations.json、predictions.json、protocol.json，inference_output.json登记包的相对路径。入口不计算准确率，由公共evaluate.py独立评分；产物可保留后重评，无需再次加载模型。

评分后scoring_bundle/metrics.json的metrics.top1_accuracy为首要指标，值为0到1；另有Top5（适用时）和F1。evaluation_summary.json汇总评分包。没有人工指定精度阈值时不自动宣称达标。小样本只验证链路。



A100使用CUDA Event与页锁定加载；物理卡由运行命令选择。
环境与挂载说明见../../environment/README.md；测试覆盖见任务zehong/README.md。未测试模型不得仅凭目录存在视为验收通过。

2026-11-16本轮状态：2图推理、评分包和公共评分通过；耗时与logits核对通过。


2026-11-17：实际权重及配置已迁入本模型weights/，选定文件已逐文件SHA256核验通过。运行示例改用本目录权重。公共dataset/仍须以本次传输状态complete为准，未完成前不启动全量。此项只说明资产就绪，不代表新的全量推理或精度验收已完成。


</details>

<!-- publication-start -->
## 迁移、资产与运行

本节说明当前可迁移入口；旧服务器绝对地址仅为历史运行位置，不是发布依赖。模型所需文件见 [assets.json](assets.json)，环境见 [environment](../../environment/README.md)。weights 必须包含实际权重、配置和自定义模型源码，不能只下载一个权重文件或复制失效软链接。

模型来源：[dima806/chest_xray_pneumonia_detection](https://huggingface.co/dima806/chest_xray_pneumonia_detection)。已记录版本：`88ed5e734541f070860c5c0f5680bcbaa8b68908`。

默认资产位置（相对于本模型目录；绝对路径也可通过参数传入）：

| 参数 | 默认位置 | 当前存在 |
| --- | --- | --- |
| --weights | `weights` | 是 |
| --dataset-root | `../../../../dataset/chest_xray_pneumonia` | 是 |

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

日志 /aoss/lijianxu/env_test_retry_20261130/dima806--chest_xray_pneumonia_detection.log。推理退出码 2，评分退出码 None。输出 /aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/result/env_test。


## A100 corrected one-sample retest

{'model': 'dima806--chest_xray_pneumonia_detection', 'status': 'failed', 'inference': 1, 'score': None, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/dima806--chest_xray_pneumonia_detection.corrected.log'}


## A100 corrected one-sample retest

{'model': 'dima806--chest_xray_pneumonia_detection', 'status': 'passed', 'inference': 0, 'score': 0, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/result/env_test_cuda12', 'log': '/aoss/lijianxu/env_test_retry_20261130/dima806--chest_xray_pneumonia_detection.cuda12.log'}


## A100 README 空环境复现 20261130

{
  "task": "classification",
  "model": "dima806--chest_xray_pneumonia_detection",
  "status": "passed",
  "detail": {
    "environment": "g01-classification",
    "inference_exit": 0,
    "score_exit": 0,
    "output": "/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/dima806--chest_xray_pneumonia_detection.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g01-classification-4461d460e30a/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/weights' --dataset-root '/aoss/model inference for GPU adaptation/dataset/chest_xray_pneumonia' --max-samples 1 --batch-size 1 --num-workers 0 --output-root '/aoss/model inference for GPU adaptation/classification/zehong/models/dima806--chest_xray_pneumonia_detection/result/env_test_readme_20261130'"
  }
}
