<!-- A100_ENV_20261122_BEGIN -->
## 当前A100共享环境（2026-11-22）

本次仅通过单样本推理与独立评分，完整数据集精度和性能仍需重新评测。

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd '/aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200'
python -B inference.py --help
```

解释器：`/data/lijianxu/env/shared/a100-g01-classification/bin/python`。实际验证输出：`/aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/result/compat_g01-classification_20261122_050815`。环境依赖和模型分组见 `../../environment/model_environment.csv`。

<!-- A100_ENV_20261122_END -->

# Sumsub-ffs-synthetic-1.0_sd_200

已在本机统一环境完成单图推理与公共评分。完整划分尚未执行评测。

模型来源 Sumsub/Sumsub-ffs-synthetic-1.0_sd_200。使用 dragonintelligence/CIFAKE-image-dataset 已发布的 test 划分，共 20000 张。FairFace 使用 0.25 图像版本。读取 Parquet 时按原标签映射到模型类号。

从分类任务目录运行。910B 请先执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`。

```bash
cd '/aoss/model inference for GPU adaptation/classification'
/data/lijianxu/env/shared/a100-g01-classification/bin/python zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/inference.py --output-root result/run_002
/data/lijianxu/env/shared/a100-g01-classification/bin/python evaluate.py --run-dir "$PWD/JinPeng/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/result/run_002"
```

默认模型目录下 result/run_001，也支持 --output-dir。--max-samples 可执行轻量测试。数据路径为 `/aoss/model inference for GPU adaptation/dataset/CIFAKE/test-00000-of-00001.parquet`。

按作者 pipeline 的实际概率对应关系，原始 logit 0 为 by human，logit 1 为 by AI。

<!-- publication-start -->
## 迁移、资产与运行

本节说明当前可迁移入口；旧服务器绝对地址仅为历史运行位置，不是发布依赖。模型所需文件见 [assets.json](assets.json)，环境见 [environment](../../environment/README.md)。weights 必须包含实际权重、配置和自定义模型源码，不能只下载一个权重文件或复制失效软链接。

模型来源：[Sumsub/Sumsub-ffs-synthetic-1.0_sd_200](https://huggingface.co/Sumsub/Sumsub-ffs-synthetic-1.0_sd_200)。未明确固定的权重版本已在资产清单标记，不能宣称固定版本复现。

默认资产位置（相对于本模型目录；绝对路径也可通过参数传入）：

| 参数 | 默认位置 | 当前存在 |
| --- | --- | --- |
| --weights | `weights` | 是 |
| --dataset | `../../../../dataset/CIFAKE/test-00000-of-00001.parquet` | 是 |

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

日志 /aoss/lijianxu/env_test_retry_20261130/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200.log。推理退出码 2，评分退出码 None。输出 /aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/result/env_test。


## A100 corrected one-sample retest

{'model': 'Sumsub--Sumsub-ffs-synthetic-1.0_sd_200', 'status': 'failed', 'inference': 1, 'score': None, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200.corrected.log'}


## A100 corrected one-sample retest

{'model': 'Sumsub--Sumsub-ffs-synthetic-1.0_sd_200', 'status': 'passed', 'inference': 0, 'score': 0, 'output': '/aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/result/env_test', 'log': '/aoss/lijianxu/env_test_retry_20261130/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200.cuda12.log'}


## A100 README 空环境复现 20261130

{
  "task": "classification",
  "model": "Sumsub--Sumsub-ffs-synthetic-1.0_sd_200",
  "status": "passed",
  "detail": {
    "environment": "g01-classification",
    "inference_exit": 0,
    "score_exit": 0,
    "output": "/aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g01-classification-4461d460e30a/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/weights' --dataset '/aoss/model inference for GPU adaptation/dataset/CIFAKE/test-00000-of-00001.parquet' --max-samples 1 --output-root '/aoss/model inference for GPU adaptation/classification/zehong/models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/result/env_test_readme_20261130'"
  }
}
