# brLVFace：人脸特征提取与跨设备评测

本项目使用 [bytedance-research/LVFace](https://huggingface.co/bytedance-research/LVFace) 的 **LVFace-B_Glint360K** 权重，输入人脸图片，输出每图一个 **512维FP32特征向量**。对应[官方源码](https://github.com/bytedance/LVFace)，已记录权重版本 `b12702ab1f5c721748e054a66dc90e1edd1f0724`。

这里的评测是：**同一图片包分别在A100、910B提取特征，再比较两端输出**。不是仅运行一端就能得到精度，也不是官方IJB-B人脸验证/识别准确率复现；本流程不计算身份匹配、TAR或FAR。

## 1. 文件与输入

```text
brLVFace/
├── inference.py          # 推理入口：加载模型、遍历图片、保存特征和耗时
├── inference/            # 预处理、官方骨干源码和提取工具
├── weights/
│   └── LVFace-B_Glint360K/LVFace-B_Glint360K.pt
├── result/               # 每次推理、比较各用一个子目录
└── README.md
```

公共评分器为 `../../../evaluate.py`，不在模型目录重复存放。环境依赖和模型对应关系见 [environment](../../environment/README.md) 及 [model_environment.csv](../../environment/model_environment.csv)。

当前A100数据包：`/aoss/model inference for GPU adaptation/dataset/LVdataset/ijbb_bundle_1000`，清单共1000项。图片包格式：

```text
ijbb_bundle_1000/
├── input_manifest.jsonl  # 每行含sample_id、relative_path、image_sha256
└── images/              # 清单引用的原图
```

两端使用同一份完整图片包，不分别重新采样。当前预处理为Pillow解码转RGB、OpenCV线性缩放至112×112、转CHW、按 `(像素/255−0.5)/0.5` 归一化；不在本入口新增人脸检测、关键点对齐或翻转测试。

## 2. 激活环境

在A100执行：

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g03-feature5
cd "/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/bytedance-research--LVFace"
```

当前环境编号 **g03-feature5**。首次搭建环境请按 `../../environment/README.md` 安装；上述命令用于激活服务器上已有环境。

## 3. 运行完整推理

在上面的模型目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 python -B inference.py \
  --weights weights \
  --bundle "/aoss/model inference for GPU adaptation/dataset/LVdataset/ijbb_bundle_1000" \
  --output-root result/comparison_001/a100
```

不传 `--max-samples` 即遍历完整1000图清单。默认 **batch64、workers8、预热3次**，模型 `fp16=False`，不额外开启AMP。A100通过 `CUDA_VISIBLE_DEVICES` 选择空闲物理卡；910B使用当前入口的 `npu:0`。

| 参数 | 含义 |
| --- | --- |
| `--weights` | 权重目录，内部需保留上文所示子目录和pt文件 |
| `--bundle` | 图片包根目录，包含清单和全部原图 |
| `--output-root` | 本次新结果目录；已有目录不覆盖，重跑请换名 |
| `--batch-size` | 每批图数，默认64 |
| `--num-workers` | CPU读图和预处理进程数，默认8 |
| `--warmup-steps` | 不计入正式耗时的预热次数，默认3 |
| `--max-samples` | 仅调试时截取前N项；完整评测不要填写 |

资产和输出的相对路径以**模型目录**解析，绝对路径也支持。迁移后修改权重、图片包参数即可；不需要保持原服务器挂载地址。输入包须完整可读。

需要先检查启动时，可使用新的目录：

```bash
CUDA_VISIBLE_DEVICES=0 python -B inference.py --max-samples 2 --output-root result/check_001
```

这只验证两图，不能拿来当1000图完整结果。使用 `-B` 可避免本次运行生成Python字节码缓存。

## 4. 查看进度、耗时和推理输出

终端 `Extract features` 显示批次进度。需要保存日志时可在命令末尾加 `> run.log 2>&1`，另一个终端用 `tail -f run.log` 查看；进度条到100%后还须确认程序正常结束。

```text
result/comparison_001/a100/
├── summary.json             # 完成状态、图片数、无效图数、性能和显存
├── inference_output.json    # 框架完成标记
├── evaluation_config.json   # 模型、预处理、实际输入输出和计时配置
├── input_manifest.jsonl     # 本次图片身份清单
├── feature_index.jsonl      # 样本ID与NPY路径、指纹及有效性
├── features/*.npy           # 每图完整512维特征
├── batch_timings.csv        # 每批实际图数和forward_ms
├── model_environment.json   # 实际软件环境
└── model_structure.txt      # 网络结构
```

`summary.json` 的关键字段：

| 字段 | 单位与含义 |
| --- | --- |
| `status` / `num_images` / `invalid_images` | 完整运行应为 `complete` / `1000` / `0` |
| `performance.forward_seconds` | 所有正式batch前向耗时之和，秒 |
| `performance.forward_mean_ms_per_image` | 前向总毫秒÷实际图数，ms/图；batch64下是均摊值 |
| `performance.forward_images_per_second` | 实际图数÷前向总秒数，图/秒 |
| `performance.end_to_end_seconds` | 正式提取并保存的墙钟耗时，秒 |
| `performance.end_to_end_images_per_second` | 实际图数÷端到端秒数，图/秒 |
| `memory.peak_allocated_bytes` / `peak_reserved_bytes` | 设备分配器峰值，字节 |

前向用设备Event只包围 `model(inputs)`；不含读图、预处理、搬运、输出回传或保存。端到端包含正式读取、预处理、搬运、前向和特征保存，排除模型加载及预热。推理 `complete` 只表示提取完成，尚不能说明两端相似度合格。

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

## 6. 指标与验收

令 `x` 为A100的完整512维特征，`y` 为910B的对应特征，逐图计算：

- 余弦相似度：`cosine = dot(x,y) / (‖x‖₂ × ‖y‖₂)`，越接近1方向越一致。
- 绝对L2：`l2_error = ‖y−x‖₂`，越小越接近。
- 相对L2：`relative_l2 = ‖y−x‖₂ / ‖x‖₂`，越小越接近；A100是分母基准。

不先池化或额外归一化向量。评分用float64计算；零范数、NaN或Inf按有效性规则处理，不能将无效值当成正常相似度。

| 评分输出 | 查看内容 |
| --- | --- |
| `result/comparison_001/evaluation/comparison_summary.json` | 比较状态、匹配及无效样本数、指标汇总、两端性能和条件差异 |
| `result/comparison_001/evaluation/image_similarity.csv` | 每图余弦、L2、相对L2等，可定位异常样本 |

验收顺序：先确认两端推理均完整1000图、无无效输出；再确认比较无文件/协议错误，全部样本均参与；最后查看相似度分布和逐图异常，并与团队**事先约定**的数值容差比较。默认不设置合格阈值，没有错误不等于自动达到精度目标。默认完整系统比较会记录两端预处理及输入张量差异，不强制锁CPU分支。

## 7. 当前验证范围与常见问题

2026-11-23已在A100和910B各用默认8worker完成两图启动验证，结果为 `result/fixed_workers8_20261123`。**不是完整1000图或跨设备相似度验收**；正式结果请按上文重新运行完整推理和评分。

- 若看到 `inference is not a package`：旧版曾因官方目录同名脚本遮蔽框架包导致worker失败，两端现已改为包内导入。使用当前 `inference/model.py`，无需重装环境或强制改workers为0。
- 若提示输出目录已存在：换一个新的 `--output-root`，不要覆盖历史结果。
- 若提示缺权重或图片：核对 `--weights` 的子目录结构及 `--bundle` 清单引用；不要仅复制缓存软链接。
- `timm` 或旧autocast接口的 `FutureWarning` 是弃用提示，和此次模块遮蔽报错不同；是否成功以程序退出和summary状态判断。

排查记录和原文件备份保存在项目外运行记录目录，不参与模型启动。此次修复未修改模型计算或环境依赖。


## A100 空环境单样本验证

状态 passed。

日志 /aoss/lijianxu/env_test_20261129/bytedance-research--LVFace.log。推理退出码 0，评分退出码 None。输出 /aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/bytedance-research--LVFace/result/env_test。


## A100 README 空环境复现 20261130

{
  "task": "image-feature-extraction",
  "model": "bytedance-research--LVFace",
  "status": "passed",
  "detail": {
    "environment": "g03-feature5",
    "inference_exit": 0,
    "score_exit": null,
    "output": "/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/bytedance-research--LVFace/result/env_test_readme_20261130",
    "log": "/aoss/lijianxu/readme_reproduction_20261130/bytedance-research--LVFace.log",
    "command": "/tmp/zehong-readme-reproduction-20261130/g03-feature5-15d4e075fa20/bin/python -B inference.py --weights '/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/bytedance-research--LVFace/weights' --bundle '/aoss/model inference for GPU adaptation/dataset/LVdataset/ijbb_bundle_1000' --max-samples 1 --batch-size 1 --num-workers 0 --warmup-steps 0 --output-root '/aoss/model inference for GPU adaptation/image-feature-extraction/zehong/models/bytedance-research--LVFace/result/env_test_readme_20261130'"
  }
}
