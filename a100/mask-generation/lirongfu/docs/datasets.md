# 掩码生成数据集与评测范围

本项目使用 8 个原始数据目录，覆盖 16 个模型。来源按数据集去重；模型选择的划分和数量见第二张表。这里只更新说明，不改变输入清单和已有结果。

年份注明其含义：论文/挑战年份与 HF 分发仓库创建年份分开；仓库创建时间不代表图像采集时间。`n.d.` 表示所查发布材料未提供可核实日期，具体访问情况见 `dataset_sources.json`。HF 元数据核查日期为 2026-12-01，其中 `checked_revision` 是本次查询的发布页面版本，不冒充本地下载版本。

## 数据来源

| 数据目录 | 数据集/分发版 | 年份及依据 | 入选理由 |
|---|---|---|---|
| `dataset/SeCVOS` | [OpenIXCLab/SeCVOS](https://huggingface.co/datasets/OpenIXCLab/SeCVOS) | [2025](https://arxiv.org/abs/2507.15852)；数据论文首次预印本 | 与语言引导视频对象分割任务一致；记录固定视频和对象清单以便重评分。 |
| `dataset/SA-1B-val` | [SA-1B public shard sa_000000](https://arxiv.org/abs/2304.02643) | [2023](https://arxiv.org/abs/2304.02643)；SAM/SA-1B 发布论文 | 同任务大规模掩码数据；SlimSAM 论文验证图像 ID 未公开，本分片不能声称严格复现论文划分。 |
| `dataset/COCO-2017` | [LVIS v1 validation annotations on COCO 2017 images](https://cocodataset.org/#download) | [2017](https://cocodataset.org/#download)；COCO 图像版本；LVIS v1 标注另列 | 实例级交互式分割需要真实掩码构造固定提示；保留既有验证实例清单，不是 COCO AP 协议。 |
| `dataset/DAVIS-2017` | [DAVIS 2017 validation](https://arxiv.org/abs/1704.00675) | [2017](https://arxiv.org/abs/1704.00675)；DAVIS2017 挑战论文 | 公开视频对象分割验证集，包含完整掩码，允许本地重复评分。 |
| `dataset/SACo-Gold` | [SA-Co Gold released image evaluation subsets](https://github.com/facebookresearch/sam3#citing-sam-3) | [2025](https://github.com/facebookresearch/sam3#citing-sam-3)；SAM3/SA-Co 发布论文 | 采用官方发布的图像评测数据；本项目统一 mIoU 与官方 cgF1 等不同，不能直接比较异名指标。 |
| `dataset/finegrain-product-masks-lite` | [finegrain/finegrain-product-masks-lite](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite) | [2024](https://huggingface.co/api/datasets/finegrain/finegrain-product-masks-lite)；HF 分发仓库创建年份 | 产品图框提示分割与模型用途对应，提供真实掩码用于本地评测。 |
| `dataset/PBench` | [tiiuae/PBench](https://huggingface.co/datasets/tiiuae/PBench) | [2026](https://huggingface.co/api/datasets/tiiuae/PBench)；HF 分发仓库创建年份 | 模型官方公开的分割基准之一；本项目选择 level_0 全集，统一 mIoU，原生 F1 不混作 mIoU。 |
| `dataset/FLARE22Train` | [FLARE 2022 training release](https://github.com/JunMa11/FLARE) | [2022](https://github.com/JunMa11/FLARE)；FLARE2022 挑战数据版本 | 公开医学器官体积与分割标注，可做任务内验证；这是训练资料上的本地测试，不是官方隐藏测试结果。 |

## 模型协议

| 模型 | 数据引用 | 已用划分 | 样本量 | 项目优先级 |
|---|---|---|---|---|
| OpenIXCLab/SeC-4B | `SeCVOS` | 已有固定验证视频清单，逐对象视频分组。 | 历史评分单元 31,514；前向帧计数 28,189 | P2 |
| Xenova/slimsam-77-uniform | `SA-1B-val` | 已下载 sa_000000 分片中的 1,133,700 个实例，固定单点提示。 | 1,133,700 个实例 | P3 |
| Zigeng/SlimSAM-uniform-77 | `SA-1B-val` | 已下载 sa_000000 分片中的 1,133,700 个实例，固定单点提示。 | 1,133,700 个实例 | P3 |
| facebook/sam-vit-base | `COCO-2017` | LVIS v1 val，19,809 张图像中的 244,645 个有效实例；真值内单点提示。 | 244,645 个实例 | P1 |
| facebook/sam-vit-huge | `COCO-2017` | LVIS v1 val，19,809 张图像中的 244,645 个有效实例；真值内单点提示。 | 244,645 个实例 | P1 |
| facebook/sam-vit-large | `COCO-2017` | LVIS v1 val，19,809 张图像中的 244,645 个有效实例；真值内单点提示。 | 244,645 个实例 | P1 |
| facebook/sam2-hiera-large | `DAVIS-2017` | 30 个验证视频；每视频首帧或固定初始化提示，逐帧传播。 | 30 个视频；实际帧/对象数以包内协议为准 | P1 |
| facebook/sam2-hiera-tiny | `DAVIS-2017` | 30 个验证视频；每视频首帧或固定初始化提示，逐帧传播。 | 30 个视频；实际帧/对象数以包内协议为准 | P1 |
| facebook/sam2.1-hiera-large | `DAVIS-2017` | 30 个验证视频；每视频首帧或固定初始化提示，逐帧传播。 | 30 个视频；实际帧/对象数以包内协议为准 | P1 |
| facebook/sam3 | `SACo-Gold` | 公开的 7 个图像子集；查询/标注记录按已发布清单执行。 | 历史前向查询数 168,202；评分单元见 protocol.json | P1 |
| facebook/sam3.1 | `DAVIS-2017` | 30 个验证视频；每视频首帧或固定初始化提示，逐帧传播。 | 30 个视频；实际帧/对象数以包内协议为准 | P1 |
| finegrain/finegrain-box-segmenter | `finegrain-product-masks-lite` | 公开轻量产品图掩码评测集。 | 120 个样本 | P2 |
| onnx-community/sam3-tracker-ONNX | `COCO-2017` | LVIS v1 val，19,809 张图像中的 244,645 个有效实例；真值内单点提示。 | 244,645 个实例 | P1 |
| tiiuae/Falcon-Perception | `PBench` | 仅 level_0，完整 1,930 个样本，最长边 1024。 | 1,930 个样本 | P2 |
| wanglab/medsam-vit-base | `FLARE22Train` | 公开训练资料中的固定5病例，逐切片、逐器官框查询。 | 病例0022、0025、0029、0040、0050；历史前向切片查询2,345 | P3 |
| yonigozlan/EdgeTAM-hf | `DAVIS-2017` | 30 个验证视频；每视频首帧或固定初始化提示，逐帧传播。 | 30 个视频；实际帧/对象数以包内协议为准 | P1 |

## 子集和训练资料的使用说明

- DAVIS2017 使用30个验证视频；LVIS使用COCO2017图片上的v1验证实例。实例提示、视频首帧初始化与对象分组属于协议的一部分。
- SlimSAM使用sa_000000公开分片的1133700实例；它不是论文未公开的验证图像ID清单。MedSAM使用FLARE2022公开训练病例。两者用于固定任务输入比较，不标为原论文独立测试结果。
- MedSAM的5个病例ID固定在模型config.json中。保留该范围是为了让设备比较使用相同输入；它不是完整FLARE2022训练集，也不用于估计隐藏测试集成绩。
- Falcon选择PBench level_0完整1930条，范围小于整个PBench的六个划分；SA-Co Gold选择已发布七个图像子集；Finegrain使用其公开Lite的120条。选一个明确子集是本项目既定范围，不能推广为全基准成绩。
- mIoU由公共评分函数计算：二值掩码交并比、实例集合一对一匹配、视频按对象聚合。采用pycocotools处理RLE和实例IoU、SciPy进行匹配；此统一指标与官方cgF1、J&F或F1分别报告，不互换。

## 项目复核优先级

P1：共享通用基准或已有明确标准test可纠偏的模型；P2：有任务专用公开输入的模型；P3：小样本、代理标签、训练分片或重复视图为主的模型。这是项目工作建议，不是官方模型排名。每个模型的原因与下一步写在 `model_priorities.json`。本次不重新评测；未来更换范围必须另存协议和结果。
