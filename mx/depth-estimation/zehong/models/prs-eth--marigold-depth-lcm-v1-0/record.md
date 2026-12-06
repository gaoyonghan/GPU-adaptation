# marigold-depth-lcm-v1-0：深度估计推理与评测

## 1. 模型、权重与评测协议

模型来源：[prs-eth/marigold-depth-lcm-v1-0](https://huggingface.co/prs-eth/marigold-depth-lcm-v1-0)。已登记版本：未固定；来源与文件记录见assets.json。权重文件和额外组件清单见[assets.json](assets.json)，不能只复制不完整缓存软链接。

当前weights顶层文件/目录：`weights/model_index.json`、`weights/scheduler`、`weights/text_encoder`、`weights/tokenizer`、`weights/unet`、`weights/vae`。

输出正深度，评分按深度空间逐图scale+shift对齐。weights必须保留完整diffusers pipeline：model_index.json、unet、vae、text_encoder、tokenizer、scheduler。默认ensemble=10、processing-resolution=768、seed=2024；本模型入口STEPS=4、DTYPE=float16；保持两端一致。

这是当前工程评测协议；有NYUv2等公共数据集并不自动代表复现了论文的原始crop、split和结果。实际对齐、深度范围和有效掩码由本模型evaluation_config.json及公共evaluate.py共同确定，不能自行改协议来提高分数。

## 2. 准备评测数据与环境

本A100数据集父目录：`/aoss/model inference for GPU adaptation/dataset`。**--dataset-root填写父目录，不是NYUv2/test子目录。** 本入口支持：KITTI, NYUv2, DIODE, Sintel。

| 数据集 | 必须保留的评测资产 |
| --- | --- |
| NYUv2 | `NYUv2/filename_list_test.txt`列出的测试RGB与深度GT，保留test/及清单相对路径 |
| KITTI | 对应RGB `image_02/data`、`proj_depth/groundtruth/image_02/*.png`及日期/drive层级 |
| DIODE | `DIODE/val/`下RGB、同名`_depth.npy`和`_depth_mask.npy` |
| Sintel | `Sintel/training/final/` RGB与`training/depth/`对应.dpt |

RGB用于推理；GT与必要mask用于独立评分，必须与RGB逐图对应。不要只迁移RGB或用预测结果代替GT。文件名、配对列表和划分保持不变；迁移后允许改数据根路径。

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g02-depth
cd "/aoss/model inference for GPU adaptation/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0"
```

环境创建和确切依赖见[environment/README.md](../../environment/README.md)；本模型登记解释器为`/data/lijianxu/env/shared/a100-g02-depth/bin/python`。本节命令激活当前服务器已有环境，新机器须按依赖说明先安装。

## 3. 完整推理

从上面的模型目录执行，输出目录须为新目录：

```bash
CUDA_VISIBLE_DEVICES=0 python -B inference.py \
  --weights weights \
  --dataset-root "/aoss/model inference for GPU adaptation/dataset" \
  --dataset NYUv2 \
  --output-root result/full_NYUv2
```

省略--max-samples即处理**NYUv2完整测试列表**，不是同时运行所有数据集。需评测其他支持数据集时，分别修改--dataset并使用result/full_KITTI、result/full_DIODE或result/full_Sintel等独立目录。 重跑请改输出名，不覆盖历史结果。

权重、数据和输出的相对路径以模型目录解析；也可传入绝对路径。A100可改CUDA_VISIBLE_DEVICES选择空闲卡，910B按当前NPU入口运行。命令保留本模型既定精度，不额外开启AMP或替换预处理。

| 可调参数 | 当前默认值（与入口一致） |
| --- | --- |
| `--num-workers` | `4` |
| `--warmup-runs` | `1` |
| `--steps` | `STEPS` |
| `--ensemble` | `10` |
| `--processing-resolution` | `768` |
| `--seed` | `2024` |

调试可加 `--max-samples 2` 并将输出改为 `result/check_001`；调试数量不代表完整评测。全部参数以 `python -B inference.py --help` 为准；同一组跨设备对照保持推理配置一致。

## 4. 独立评分

推理成功后仍在本模型目录执行：

```bash
python -B ../../../evaluate.py \
  --run-dir "$PWD/result/full_NYUv2" \
  --dataset-root "/aoss/model inference for GPU adaptation/dataset"
```

$PWD是当前终端所在目录，必须先cd到本模型目录；双引号保留路径中的空格。评分相对路径以任务目录解析，因此这里显式传绝对路径。迁移结果后使用新的--dataset-root即可重新定位同一套GT，不需重新推理。

评分读取inference_output.json、evaluation_config.json、逐图inference_records.csv和对应预测NPY及GT，CPU即可执行。不是读取模型权重重跑前向。请保留原始预测，不使用删除raw结果选项，方便跨设备复核。

## 5. 进度、输出与验收

终端显示提取进度；保存日志可在推理命令末尾加 `> inference.log 2>&1`，用 `tail -f inference.log`查看。程序正常退出后检查inference_output.json的state为completed，且实际样本数等于所选测试划分；目录存在或help可运行不是完整验收。

| 文件 | 内容 |
| --- | --- |
| `result/full_NYUv2/inference_summary.json` | 推理图数和前向/端到端耗时，通常按datasets和overall组织 |
| `evaluation_config.json` | 输出语义、数据根、对齐协议及实际运行设置 |
| `NYUv2/inference_records.csv` | RGB、GT、预测对应关系与逐图forward_ms |
| `NYUv2/raw_predictions/*.npy`（部分入口名为predictions/） | 原始深度/逆深度预测，按CSV所指路径读取 |
| `inference_output.json` | 推理完成或失败状态 |
| `summary.json`、`summary.csv` | 评分后生成的数据集指标、成功/跳过/失败数及计时汇总 |

前向计时：累计VAE encode/decode、所有UNet和实际text encoder调用；调度器、ensemble聚合和外部CPU处理不计入前向。 端到端记录正式数据读取、处理、推理与保存阶段，排除模型加载和预热；具体范围见本次配置。离线评分耗时不是模型前向耗时。

推理摘要的datasets.<数据集>及overall中，forward_ms_per_image为ms/图，forward_images_per_second为图/秒，forward_seconds为总秒数；旧兼容字段可能为mean_forward_ms、forward_fps、total_forward_seconds。stage1_dataset_seconds/stage1_dataset_fps为提取保存的秒数/图每秒。缺失字段不要据空值推断为0；以本次实际JSON为准。评分后的summary中计时通常在datasets.<数据集>.evaluation及overall.evaluation。

精度检查abs_rel、rmse、log10（越低越好）与delta1/delta2/delta3（越高越好，阈值为1.25、1.25²和1.25³）；指标实际键名以summary为准。按本模型协议完成对齐后计算，不能混比metric depth与逆深度对齐结果。逐图明细及汇总位置以评分终端输出为准。

验收须核对完整样本、successful/skipped/failed数量以及精度和耗时；无有效GT的跳过项应如实保留。当前已有小样本兼容记录不自动等于本环境全量验收。本次只核对并更新使用说明，未重跑全量或改模型/评分算法。


## A100 空环境单样本验证

状态 install_failed。

安装日志 /aoss/lijianxu/env_test_20261129/3.11.16-342c5f06f268.install.log，退出码 124。


## A100 README 空环境复现 20261130

{
  "task": "depth-estimation",
  "model": "prs-eth--marigold-depth-lcm-v1-0",
  "status": "environment_failed",
  "detail": {
    "environment": "g02-depth",
    "exit_code": 1
  }
}


验证状态更正：g02-depth 已安装且 pip check 与 CUDA 卷积检查通过。批处理误用前一个模型的推理退出码，本模型未启动推理，待复测。


## A100 empty environment depth retest

/tmp/zehong-readme-reproduction-20261130/g02-depth-4c0f0ae35d76/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0/weights' --dataset-root '/aoss/model inference for GPU adaptation/dataset' --dataset NYUv2 --max-samples 1 --output-root '/aoss/model inference for GPU adaptation/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0/result/env_test_readme_fix_20261130'
/tmp/zehong-readme-reproduction-20261130/g02-depth-4c0f0ae35d76/bin/python -B '/aoss/model inference for GPU adaptation/depth-estimation/evaluate.py' --run-dir '/aoss/model inference for GPU adaptation/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0/result/env_test_readme_fix_20261130'
{"task": "depth-estimation", "model": "prs-eth--marigold-depth-lcm-v1-0", "status": "passed", "inference": 0, "score": 0, "output": "/aoss/model inference for GPU adaptation/depth-estimation/zehong/models/prs-eth--marigold-depth-lcm-v1-0/result/env_test_readme_fix_20261130", "log": "/aoss/lijianxu/readme_reproduction_20261130/prs-eth--marigold-depth-lcm-v1-0.fix.log"}
