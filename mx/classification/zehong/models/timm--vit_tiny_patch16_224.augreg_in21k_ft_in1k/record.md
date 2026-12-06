## Unified launch interface (2026-11-20)

Activate this model's documented environment first. From the classification task folder:

```bash
cd "/aoss/model inference for GPU adaptation/classification"
python "zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/inference.py" --output-root result/run_002
python evaluate.py --run-dir "zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/result/run_002"
```

With no output option, inference writes model-local `result/run_001`.
`--output-root` and legacy `--output-dir` are aliases; both resolve relative paths against this model folder, regardless of the current working directory. Existing output directories are rejected; select a new name to preserve previous results. Unlike older examples below, command-line relative output paths are no longer terminal-relative. For the public evaluator, relative `--run-dir` remains classification-task-relative; use an absolute path when in doubt.

Inference uses the complete configured native split unless `--max-samples` is explicitly supplied; no mandatory smoke stage is added. The native split can differ by model and is not automatically an independent test set. Inference automatically exports the standard classification scoring bundle; task-root `evaluate.py` scores it separately without another forward pass. A completed subset is not a complete-dataset evaluation. Model loading, preprocessing, numerical settings and timing are preserved.

This update aligns the output interface; it does not claim a new inference or accuracy validation. Model-specific options and environment requirements remain below. No `--phase`, `--prepare-only`, or resume behavior is implied.

---

# vit_tiny_patch16_224.augreg_in21k_ft_in1k

## 当前A100共享环境

环境`g01-classification`，持久路径`/data/lijianxu/env/shared/a100-g01-classification`。本环境仅完成单样本推理和独立评分，不代表全量精度/性能验收；旧环境和旧结果保留。

### 激活环境

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k'
```

### 完整推理

```bash
python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/weights' --output-dir result/full --dataset-root /data/zineng/Imagenet-1k/ILSVRC___imagenet-1k
```

结果目录须尚不存在；上例移除了调试样本、batch和workers覆盖，沿用入口默认值。权重、数据、输出路径均可编辑。AFS挂载/data，AOSS挂载/aoss。默认batch的全量稳定性尚未在新环境验证。

### 独立评测

```bash
python -B ../../../evaluate.py --run-dir result/full
```

评分独立读取推理保存的GT、预测和协议，不重新加载模型。完整数据范围使用入口支持的数据集，迁移数据时修改--dataset-root。

### 进度与验收

终端日志反映进度。先核对本次inference_output.json完成状态、实际样本数、评分输出及无效输出；延时读取本次summary/inference_summary和逐图或batch计时。离线评分不测前向耗时；单图兼容测试不能用于效率排名。完整结果字段和模型特定协议见下方原说明。本轮未更改模型加载、预处理、精度或计时。

<details>
<summary>原运行说明（旧环境和历史记录）</summary>

# vit_tiny_patch16_224.augreg_in21k_ft_in1k
来源：A100 `/data/zineng/timm-vit_tiny_patch16_224.augreg_in21k_ft_in1k`。框架入口 `inference.py`；实现放在 `inference/`。保留原分类头、FP32默认推理、不启用AMP。
数据集：imagenet-1k，split `validation`。标签沿用原生整数顺序，不按预测或类别文本重排。年龄分类核对年龄区间；ImageNet命名差异只记录，不自动改映射。

权重与数据根路径见 `inference/config.json`；支持命令行覆盖。MIT-b1沿用批评测timm预处理，不与原单图demo的HF processor混用。timm模型保留各自预训练配置；Mamba沿用原批评测224/bilinear配置。
检查参数（不加载模型）：
```bash
/data/zineng/naver-ai_rdne_tiny.nv_in1k/rdnet/bin/python '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/inference.py' --help
```
下列命令仅作将来可选轻量验证示例，**本轮没有执行**；910B运行前先加载CANN `source /usr/local/Ascend/ascend-toolkit/set_env.sh`。
```bash
/data/zineng/naver-ai_rdne_tiny.nv_in1k/rdnet/bin/python '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/inference.py' --max-samples 1 --batch-size 1 --num-workers 0 --warmup-steps 0
```
完成推理后才调用公共离线评测（不能对空目录/不完整运行评分）：
```bash
/data/zineng/naver-ai_rdne_tiny.nv_in1k/rdnet/bin/python '/aoss/model inference for GPU adaptation/classification/evaluate.py' --run-dir '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/result/实际运行目录'
```
产物：独立annotations、logits.npy、predictions.csv、batch_timings.csv、inference_summary.json、model_environment.json、model_structure.txt、scoring_bundle和完成清单。设备Events仅包围`model(images)`；E2E包含正式迭代/CSV和logits保存，不含模型加载、预热、最终bundle发布或离线评分。异常不发布完成标记，不静默跳样本。
当前状态：框架/依赖/静态接口检查；不代表精度、算子、前向或性能验证。范围及统一评测方法见owner `evaluation_scope.md`。

实际验证：语法、CLI、依赖模块导入、权重路径及原生split分片存在性通过；模型未实例化、未前向。


</details>


<!-- DATASET_TRANSFER_STATUS -->
## 数据集传输状态

数据集：`zineng/Imagenet-1k/ILSVRC___imagenet-1k`。状态：传输完成（rsync按大小续传，退出0；未做逐文件哈希）。目标：`/aoss/model inference for GPU adaptation/dataset/zineng/Imagenet-1k/ILSVRC___imagenet-1k`。
单组传输超过2小时则保留已传文件并滞后，避免阻挡其他模型；传输完成不等于模型评测已验证。原AFS数据不删除。
<!-- /DATASET_TRANSFER_STATUS -->

<!-- publication-start -->
## 迁移、资产与运行

本节说明当前可迁移入口；旧服务器绝对地址仅为历史运行位置，不是发布依赖。模型所需文件见 [assets.json](assets.json)，环境见 [environment](../../environment/README.md)。weights 必须包含实际权重、配置和自定义模型源码，不能只下载一个权重文件或复制失效软链接。

模型来源：[timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k](https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k)。已记录版本：`7d3afdd0cf93ad84d986eb2d6bcc5812ebd0b106`。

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

日志 /aoss/lijianxu/env_test_retry_20261130/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k.log。推理退出码 2，评分退出码 None。输出 /aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/result/env_test。


## A100 corrected one-sample retest

{'model': 'timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k', 'status': 'passed', 'inference': 0, 'score': 0, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k.cuda12.log'}


## A100 README 空环境复现 20261130

{
  "task": "classification",
  "model": "timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k",
  "status": "passed",
  "detail": {
    "environment": "g01-classification",
    "inference_exit": 0,
    "score_exit": 0,
    "output": "/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g01-classification-4461d460e30a/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/weights' --dataset-root '/aoss/model inference for GPU adaptation/dataset/ILSVRC___imagenet-1k' --max-samples 1 --batch-size 1 --num-workers 0 --warmup-steps 0 --output-root '/aoss/model inference for GPU adaptation/classification/zehong/models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/result/env_test_readme_20261130'"
  }
}
