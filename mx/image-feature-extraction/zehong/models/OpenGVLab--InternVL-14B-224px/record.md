# InternVL-14B-224px：特征提取与跨设备比较

## 1. 流程和资产

同一份输入分别在A100与910B运行本模型，保留完整特征，再把两端结果放到同一台机器调用任务evaluate.py。单端推理完成不代表跨设备相似度合格。本流程计算输出一致性，不自动复现模型论文的下游任务准确率。

本模型的原始输入、预处理、输出选择及额外资产说明见文末“模型资料”；完整资产登记见[assets.json](assets.json)。不要把多模态、医学或地理模型的数据换成普通图片而仍称同一评测。两端使用相同样本和模型权重，不重新随机选取。

| 参数 | 默认资产位置（模型目录相对路径） |
| --- | --- |
| --weights | `weights` |
| --bundle | `../../../../dataset/coco_val_bundle_1000` |

## 2. 激活当前A100环境

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g04-feature4
cd "/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/OpenGVLab--InternVL-14B-224px"
```

环境依赖、新机器安装方法和模型映射见[environment](../../environment/README.md)及[model_environment.csv](../../environment/model_environment.csv)。这里是现有服务器激活方式；迁移后替换环境和模型目录路径。

## 3. 完整推理

从上面的模型目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 python -B inference.py --weights weights --bundle ../../../../dataset/coco_val_bundle_1000 --output-root result/comparison_001/a100
```

不填写--max-samples，处理该入口默认完整数据范围。输入和权重参数可以改为实际绝对路径；当前默认值及样本数见assets.json。输出目录应尚不存在，重复实验须换批次名。A100可修改CUDA_VISIBLE_DEVICES选择空闲卡，910B沿用本入口NPU设置。保持模型既定精度和预处理，不额外添加AMP或锁CPU分支。

--output-root只改变输出位置，不改变模型和计时。需要先测试时可在入口支持的情况下加--max-samples 2，并换为result/check_001；调试结果不能冒充完整评测。其他参数使用python -B inference.py --help核对。

## 4. 进度、结果和耗时

终端进度显示当前处理数量；要留日志可在推理命令末尾加 `> inference.log 2>&1`，另开终端tail -f inference.log查看。完成后检查summary.json或inference_summary.json的状态和实际样本数，不能仅根据目录存在或进度100%判断成功。

每端结果目录应保留summary.json、evaluation_config.json、input_manifest.jsonl、feature_index.jsonl及features/引用的全部NPY；模型若使用扩展输出协议，按本模型资料保留附加文件。batch_timings.csv、model_environment.json等用于核查性能和环境。

常见耗时在summary.json的performance：forward_seconds为前向总秒数，forward_mean_ms_per_image为均摊ms/图，forward_images_per_second为图/秒，end_to_end_seconds为提取保存墙钟秒数。具体边界以本模型evaluation_config.json和原始说明为准；不得将batch均摊值视为单请求延迟，也不能混用调试与全量结果。

## 5. 汇合两端结果并运行评分

每次对比使用独立批次目录。A100直接输出到a100/，910B直接输出到910b/，不必重复复制本机已有结果：

```text
result/comparison_001/
├── a100/          # A100完整推理输出
├── 910b/          # 910B完整推理输出
└── evaluation/    # evaluate.py生成的比较报告
```

两端都完成推理后，选择其中一台作为评分主机，把另一端**整个输出目录**传入本机的同级目录。比如在910B评分，就将A100的a100/目录传到910B本模型result/comparison_001/下。反向操作也可以。

以下rsync命令是传输模板，需将主机、SSH端口和绝对路径替换为实际值；在能访问源主机的目标主机终端执行。跨平台模型目录前缀可能不同，不要直接复制另一端绝对路径：

```bash
# 例：在910B接收A100输出，先cd到910B模型目录
mkdir -p result/comparison_001/a100
rsync -a --info=progress2 -e 'ssh -p <A100端口>' \
  '<用户>@<A100主机>:/A100模型绝对路径/result/comparison_001/a100/' \
  "$PWD/result/comparison_001/a100/"
```

源目录末尾的 `/` 表示复制其内容，最终应直接存在 `a100/summary.json`，不要变成a100/a100/。传输需包含全部features/及索引、配置、清单、summary；不能只传NPY。不要把两次不同条件的输出混在同一批次；本机目录已有有效结果时不要覆盖。

确认两端目录完整后，**先cd到本模型目录**，再执行：

```bash
python -B ../../../evaluate.py \
  --baseline "$PWD/result/comparison_001/a100" \
  --candidate "$PWD/result/comparison_001/910b" \
  --output-root "$PWD/result/comparison_001/evaluation"
```

`$PWD`是终端当前目录的绝对路径，执行pwd可查看；它不是脚本自动定位的模型目录。这里用绝对路径，避免评分器按任务目录解析相对路径产生歧义。evaluation/必须尚不存在。换一轮实验时将两端命令中的comparison_001统一改为comparison_002。

评分不加载模型、不重新推理。baseline固定为A100，是相对L2的分母；candidate为910B。每图完整输出展平为x、y：`cosine=dot(x,y)/(‖x‖₂‖y‖₂)`、`l2_error=‖y−x‖₂`、`relative_l2=‖y−x‖₂/‖x‖₂`。

输出evaluation/comparison_summary.json为状态、相似度统计及两端性能；image_similarity.csv为逐图指标。先核对两端提取完成、样本数一致且无无效特征，再检查比较状态、逐图异常及事先约定的容差。未设置阈值时报告实测值，不自动认定精度达标。前向性能来自原推理summary，离线评分耗时不计入推理延时。

## 模型资产与评测输入

模型来源：[OpenGVLab/InternVL-14B-224px](https://huggingface.co/OpenGVLab/InternVL-14B-224px)。已登记版本：c72300cb8a7ffa62130b54c3deed814acc9d2a61。

weights顶层应保留：`weights/__init__.py`、`weights/config.json`、`weights/configuration_intern_vit.py`、`weights/configuration_internvl.py`、`weights/flash_attention.py`、`weights/model-00001-of-00003.safetensors`、`weights/model-00002-of-00003.safetensors`、`weights/model-00003-of-00003.safetensors`、`weights/model.safetensors.index.json`、`weights/modeling_intern_vit.py`、`weights/modeling_internvl.py`、`weights/modeling_qllama.py`、`weights/preprocessor_config.json`、`weights/pytorch_model-00003-of-00003.bin`、`weights/pytorch_model.bin.index.json`、`weights/special_tokens_map.json`、`weights/tokenizer_config.json`。额外加载组件以assets.json为准，不只复制单个主权重。

评测包：`../../../../dataset/coco_val_bundle_1000`；登记样本数：1000；清单：`input_manifest.jsonl`。这是本项目实际工程输入，不自动等同官方论文评测集。

图片包至少包含input_manifest.jsonl及其引用的原图，标准身份字段为sample_id、relative_path、image_sha256；如assets.json列出normalization、波段、文本或其他元数据，必须随包保留，不能按普通RGB图片删减。采样过程未记录的部分保留未知。

模型专用的加载、预处理、forward和输出选择分别保留在inference/源码；本次只清理文档，不改变其实现。当前验证范围以模型已有运行记录为准，不能将文档齐全视为所有模型已全量验收。历史环境切换和旧路径记录已归档到项目外运行记录。


## A100 空环境单样本验证

状态 passed。

日志 /aoss/lijianxu/env_test_20261129/OpenGVLab--InternVL-14B-224px.log。推理退出码 0，评分退出码 None。输出 /aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/OpenGVLab--InternVL-14B-224px/result/env_test。


## A100 README 空环境复现 20261130

{
  "task": "image-feature-extraction",
  "model": "OpenGVLab--InternVL-14B-224px",
  "status": "passed",
  "detail": {
    "environment": "g04-feature4",
    "inference_exit": 0,
    "score_exit": null,
    "output": "/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/OpenGVLab--InternVL-14B-224px/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/OpenGVLab--InternVL-14B-224px.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g04-feature4-1a1fa4a173e4/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/OpenGVLab--InternVL-14B-224px/weights' --bundle '/aoss/model inference for GPU adaptation/dataset/coco_val_bundle_1000' --max-samples 1 --batch-size 1 --num-workers 0 --warmup-steps 0 --output-root '/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/OpenGVLab--InternVL-14B-224px/result/env_test_readme_20261130'"
  }
}
