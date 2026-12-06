## Unified launch interface (2026-11-20)

## 当前共享环境与权重补齐（2026-11-22）

权重和配置从910B对应模型weights/恢复至本目录weights/。当前使用g01-classification：

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd "/aoss/model inference for GPU adaptation/classification/zehong/models/nateraw--vit-base-food101"
python -B inference.py --weights weights --output-root result/run_001
python -B ../../../evaluate.py --run-dir "$PWD/result/run_001"
```

本环境已通过单样本推理及独立评分，结果result/recovered_g01_20261122。正式全量评测省略--max-samples，并使用尚不存在的新结果目录。本次未修改模型加载、预处理、精度和计时源码，不需因权重补齐更改评分协议；共享环境的正式全量精度和性能仍需重跑。历史说明中的旧环境仅供追溯，当前以本段及environment/model_environment.csv为准。

Activate this model's documented environment first. From the classification task folder:

```bash
cd "/aoss/model inference for GPU adaptation/classification"
python "zehong/models/nateraw--vit-base-food101/inference.py" --output-root result/run_002
python evaluate.py --run-dir "zehong/models/nateraw--vit-base-food101/result/run_002"
```

With no output option, inference writes model-local `result/run_001`.
`--output-root` and legacy `--output-dir` are aliases; both resolve relative paths against this model folder, regardless of the current working directory. Existing output directories are rejected; select a new name to preserve previous results. Unlike older examples below, command-line relative output paths are no longer terminal-relative. For the public evaluator, relative `--run-dir` remains classification-task-relative; use an absolute path when in doubt.

Inference uses the complete configured native split unless `--max-samples` is explicitly supplied; no mandatory smoke stage is added. The native split can differ by model and is not automatically an independent test set. Inference automatically exports the standard classification scoring bundle; task-root `evaluate.py` scores it separately without another forward pass. A completed subset is not a complete-dataset evaluation. Model loading, preprocessing, numerical settings and timing are preserved.

This update aligns the output interface; it does not claim a new inference or accuracy validation. Model-specific options and environment requirements remain below. No `--phase`, `--prepare-only`, or resume behavior is implied.

---

# nateraw/vit-base-food101

负责人songjie。入口inference.py只负责推理、前向计时和标准评分包；公共evaluate.py独立评分。

```bash
/path/to/python -B zehong/models/nateraw--vit-base-food101/inference.py --weights /path/to/model --dataset-root /path/to/food101 --max-samples 2 --output-dir zehong/models/nateraw--vit-base-food101/result/debug
/path/to/scoring_python -B evaluate.py --run-dir zehong/models/nateraw--vit-base-food101/result/debug
```
在任务目录执行。910B先source /usr/local/Ascend/ascend-toolkit/set_env.sh；N卡用CUDA_VISIBLE_DEVICES选择空闲卡。权重默认本模型weights/，数据默认公共根dataset/food101；参数可改，不强制旧挂载路径。

默认batch64、workers8（Fastai为0）、warmup3；不新增AMP/half、不锁CPU分支。模型加载使用原HF/timm/Fastai接口；timm本地文件通过官方过滤器加载。GT保留原测试/验证划分及模型类别对应。

result/<run>/保留完整logits.npy、独立GT annotations.json、predictions.csv、batch_timings.csv、inference_summary.json及scoring_bundle。Event仅包围模型调用；读图、预处理、H2D、D2H、文件保存不在前向。端到端为正式读取至保存，不含模型加载、预热、离线评分。批量ms/图为均摊值。公共评分读取scoring_bundle，metrics.json中top1_accuracy为0..1比例。--max-samples只作调试，省略才是全量。

环境和实际测试范围见songjie/environment及STATUS.csv；代码生成不代表已通过实际设备验收。

历史Python记录：`/data/lijianxu/.env_tools/miniconda3/envs/transf/bin/python`。依赖清单：`../../environment/env_c05beb195d.txt`，旧路径存在性及设备构建需核验，不能把历史记录当作当前已通过。

## 当前资源与验证
Python候选：`/data/lijianxu/.env_tools/miniconda3/envs/transf/bin/python`。该A100路径存在；已读取实际包版本。
现有权重路径：`/data/lijianxu/hf_cache/models--eslamxm--vit-base-food101/snapshots/f99f99a033a9a86ee31f48f1f387bdd7297a62da`，以--weights传入；仅路径存在检查，不等于每个权重都已加载。
原数据参考：`/data/lijianxu/datasets/food101`，存在，以--dataset-root或--bundle覆盖。
评分Python需安装NumPy和scikit-learn；可以使用与模型加载不同的现有评分环境，不必为评分升级模型环境。


## 新增模型加载说明
原入口使用AutoImageProcessor及AutoModelForImageClassification.from_pretrained(..., device_map="auto")。本框架仍使用相同HF类与配置，但明确放到指定单卡，不使用自动跨卡/CPU卸载；不显式设置torch_dtype、不新增AMP。Food101 validation的独立GT按模型类别名映射；前向Event仅包围模型调用，预处理和数据搬运不在计时内。模型revision为55859a2a13495f714060e34f150031e616fce549。

## 本次检查结论
两端均已尝试实际加载。55859a2a13495f714060e34f150031e616fce549缓存目录只有config.json、preprocessor_config.json，没有PyTorch权重；常见旧缓存位置也未找到现成权重。因此当前仅框架/语法/入口检查通过，未执行前向或评分，没有延迟或准确率可报告。补齐该revision的完整权重后，通过--weights指定完整目录再运行上述命令；不使用随机初始化代替预训练模型。


<!-- DATASET_TRANSFER_STATUS -->
## 数据集传输状态

数据集：`food101`。状态：传输完成（rsync按大小续传，退出0；未做逐文件哈希）。目标：`/aoss/model inference for GPU adaptation/dataset/food101`。
单组传输超过2小时则保留已传文件并滞后，避免阻挡其他模型；传输完成不等于模型评测已验证。原AFS数据不删除。
<!-- /DATASET_TRANSFER_STATUS -->

<!-- publication-start -->
## 迁移、资产与运行

本节说明当前可迁移入口；旧服务器绝对地址仅为历史运行位置，不是发布依赖。模型所需文件见 [assets.json](assets.json)，环境见 [environment](../../environment/README.md)。weights 必须包含实际权重、配置和自定义模型源码，不能只下载一个权重文件或复制失效软链接。

模型来源：[nateraw/vit-base-food101](https://huggingface.co/nateraw/vit-base-food101)。已记录版本：`f99f99a033a9a86ee31f48f1f387bdd7297a62da`。

默认资产位置（相对于本模型目录；绝对路径也可通过参数传入）：

| 参数 | 默认位置 | 当前存在 |
| --- | --- | --- |
| --weights | `weights` | 是 |
| --dataset-root | `../../../../dataset/food101` | 是 |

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

日志 /aoss/lijianxu/env_test_retry_20261130/nateraw--vit-base-food101.log。推理退出码 2，评分退出码 None。输出 /aoss/model inference for GPU adaptation/classification/zehong/models/nateraw--vit-base-food101/result/env_test。


## A100 corrected one-sample retest

{'model': 'nateraw--vit-base-food101', 'status': 'passed', 'inference': 0, 'score': 0, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/nateraw--vit-base-food101/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/nateraw--vit-base-food101.cuda12.log'}


## A100 README 空环境复现 20261130

{
  "task": "classification",
  "model": "nateraw--vit-base-food101",
  "status": "passed",
  "detail": {
    "environment": "g01-classification",
    "inference_exit": 0,
    "score_exit": 0,
    "output": "/aoss/model inference for GPU adaptation/classification/zehong/models/nateraw--vit-base-food101/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/nateraw--vit-base-food101.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g01-classification-4461d460e30a/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/nateraw--vit-base-food101/weights' --dataset-root '/aoss/model inference for GPU adaptation/dataset/food101' --max-samples 1 --batch-size 1 --num-workers 0 --warmup-steps 0 --output-root '/aoss/model inference for GPU adaptation/classification/zehong/models/nateraw--vit-base-food101/result/env_test_readme_20261130'"
  }
}
