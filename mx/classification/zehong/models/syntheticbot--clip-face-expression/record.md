<!-- A100_ENV_20261122_BEGIN -->
## 当前A100共享环境（2026-11-22）

本次仅通过单样本推理与独立评分，完整数据集精度和性能仍需重新评测。

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd '/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression'
python -B inference.py --help
```

解释器：`/data/lijianxu/env/shared/a100-g01-classification/bin/python`。实际验证输出：`/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/result/compat_g01-classification_20261122_053918`。环境依赖和模型分组见 `../../environment/model_environment.csv`。

<!-- A100_ENV_20261122_END -->

## Unified launch interface (2026-11-20)

Activate this model's documented environment first. From the classification task folder:

```bash
cd "/aoss/model inference for GPU adaptation/classification"
python "zehong/models/syntheticbot--clip-face-expression/inference.py" --output-root result/run_002
python evaluate.py --run-dir "zehong/models/syntheticbot--clip-face-expression/result/run_002"
```

With no output option, inference writes model-local `result/run_001`.
`--output-root` and legacy `--output-dir` are aliases; both resolve relative paths against this model folder, regardless of the current working directory. Existing output directories are rejected; select a new name to preserve previous results. Unlike older examples below, command-line relative output paths are no longer terminal-relative. For the public evaluator, relative `--run-dir` remains classification-task-relative; use an absolute path when in doubt.

Inference uses the complete configured native split unless `--max-samples` is explicitly supplied; no mandatory smoke stage is added. The native split can differ by model and is not automatically an independent test set. Inference automatically exports the standard classification scoring bundle; task-root `evaluate.py` scores it separately without another forward pass. A completed subset is not a complete-dataset evaluation. Model loading, preprocessing, numerical settings and timing are preserved.

This update aligns the output interface; it does not claim a new inference or accuracy validation. Model-specific options and environment requirements remain below. No `--phase`, `--prepare-only`, or resume behavior is implied.

---

# clip-face-expression

原始代码：`/data/lijianxu/JinPeng/image-classification/clip-face-expression`。inference/model.py保留模型加载/包装，inference/data.py保留数据划分、GT映射与预处理；inference/runner.py仅前向、计时和评分包转换，不计算准确率。

```bash
<模型Python> -B inference.py --weights /完整本地权重 --dataset-root /本模型数据根 --max-samples 2 --num-workers 0 --output-dir result/debug
<评分Python> -B ../../../evaluate.py --run-dir /完整路径/result/debug
```

CLIP模型另需 --vision-weights /完整CLIP骨干权重。SPIDER保留5×5上下文及test划分，官方Accuracy口径是宏召回，对应公共balanced_accuracy；小样本未覆盖所有类不能称为官方精度。缺少GT或无效标签报错，不补造或静默丢弃。CheXpert使用独立14标签AUROC协议，不能套单标签或五标签阈值指标。

默认batch64/workers8/warmup3，具体原生图像分辨率保留；显式路径按当前目录解析，默认数据相对项目根。Event只包模型调用，端到端排除加载、预热和离线评分。环境及实测覆盖见 ../../environment/model_environment.csv 和 ../../../../.zehong-merge-20261127_084924/classification/JinPeng/STATUS.csv。

本机已读环境元数据：`/data/lijianxu/.env_tools/conda_envs/jinpeng_clip/bin/python`。既有权重候选：`/data/lijianxu/hf_cache/models--syntheticbot--clip-face-expression/snapshots/861d1156c6ef8fee8915184167d5d82ee5d195b9`；数据候选：`/data/lijianxu/datasets/FER-2013`。候选路径需实际加载检查，不代表资产完整。


本轮最新验证：`small_sample_inference_and_score_passed`，样本数 2，原始结果：`/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/result/debug_repaired_a100_20261116`。小样本不是全量精度/性能验收。


<!-- DATASET_TRANSFER_STATUS -->
## 数据集传输状态

数据集：`FER-2013`。状态：传输完成（rsync按大小续传，退出0；未做逐文件哈希）。目标：`/aoss/model inference for GPU adaptation/dataset/FER-2013`。
单组传输超过2小时则保留已传文件并滞后，避免阻挡其他模型；传输完成不等于模型评测已验证。原AFS数据不删除。
<!-- /DATASET_TRANSFER_STATUS -->

<!-- publication-start -->
## 迁移、资产与运行

本节说明当前可迁移入口；旧服务器绝对地址仅为历史运行位置，不是发布依赖。模型所需文件见 [assets.json](assets.json)，环境见 [environment](../../environment/README.md)。weights 必须包含实际权重、配置和自定义模型源码，不能只下载一个权重文件或复制失效软链接。

模型来源：[syntheticbot/clip-face-expression](https://huggingface.co/syntheticbot/clip-face-expression)。已记录版本：`861d1156c6ef8fee8915184167d5d82ee5d195b9`。

默认资产位置（相对于本模型目录；绝对路径也可通过参数传入）：

| 参数 | 默认位置 | 当前存在 |
| --- | --- | --- |
| --weights | `weights` | 是 |
| --vision-weights | `weights/vision` | 是 |
| --hf-cache | `weights/.runtime_cache` | 是 |
| --dataset-root | `../../../../dataset/FER-2013` | 是 |

先按 environment 安装并激活对应平台环境，再在本模型目录执行：

```bash
python -B inference.py --output-root result/full --vision-weights weights/vision
python -B ../../../evaluate.py --run-dir "$PWD/result/full"
```

省略 `--max-samples` 为完整声明数据划分；需要小样本调试且入口支持时可指定该参数。输出目录必须使用新名称。输入参数与数据划分不因本轮路径整理改变。

本轮只完成当前根目录的路径整理和静态检查，换根目录实测及全量评测另行记录，不能把历史结果视为本轮新结果。
<!-- publication-end -->

<!-- asset-supplement-start -->
### 完整资产与来源

本模型的必要文件和可编辑路径以 `assets.json` 为准。主权重之外的骨干、文本塔及pipeline组件必须一并准备。目录中的旧服务器地址仅作历史追溯，不应作为迁移后的必需路径。未明确记录的原始来源或commit保留待确认；这与已有本地权重是否能加载是两件事。

需通过--vision-weights weights/vision提供完整CLIPVision骨干，不能只下载分类器权重。
<!-- asset-supplement-end -->


## A100 空环境单样本验证

状态 install_failed。

安装日志 /aoss/lijianxu/env_test_20261129/3.10.21-fd82ab7f07e4.install.log，退出码 2。


## A100 空环境单样本验证

状态 test_failed。

日志 /aoss/lijianxu/env_test_retry_20261130/syntheticbot--clip-face-expression.log。推理退出码 1，评分退出码 None。输出 /aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/result/env_test。


## A100 corrected one-sample retest

{'model': 'syntheticbot--clip-face-expression', 'status': 'passed', 'inference': 0, 'score': 0, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/syntheticbot--clip-face-expression.cuda12.log'}


## A100 README 空环境复现 20261130

{
  "task": "classification",
  "model": "syntheticbot--clip-face-expression",
  "status": "passed",
  "detail": {
    "environment": "g01-classification",
    "inference_exit": 0,
    "score_exit": 0,
    "output": "/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/syntheticbot--clip-face-expression.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g01-classification-4461d460e30a/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/weights' --vision-weights '/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/weights/vision' --hf-cache '/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/weights/.runtime_cache' --dataset-root '/aoss/model inference for GPU adaptation/dataset/FER-2013' --max-samples 1 --batch-size 1 --num-workers 0 --warmup-steps 0 --output-root '/aoss/model inference for GPU adaptation/classification/zehong/models/syntheticbot--clip-face-expression/result/env_test_readme_20261130'"
  }
}
