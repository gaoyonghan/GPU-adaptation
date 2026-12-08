# 910B 掩码模型索引

[掩码任务](../README.md) · [环境说明](environment/README.md) · [环境映射](environment/model_environment.csv) · [数据协议](docs/datasets-910b.md)

以下 13 个模型共用已有的 mask-pytorch-npu 环境。先按模型 README 运行小样本，再按固定协议进行全量核验；提示、采样单位和样本范围以各模型页为准。

| 模型 | 数据集 | 小样本检查 | 全量范围 |
| --- | --- | --- | --- |
| [OpenIXCLab__SeC-4B](models/OpenIXCLab__SeC-4B/README.md) | `SeCVOS` | 1 个完整视频 | 历史评分单元 31,514；前向帧计数 28,189 |
| [Zigeng__SlimSAM-uniform-77](models/Zigeng__SlimSAM-uniform-77/README.md) | `SA-1B-val` | 64 个实例点提示 | 1,133,700 个实例 |
| [facebook__sam-vit-base](models/facebook__sam-vit-base/README.md) | `COCO-2017` | 2 个实例点提示 | 244,645 个实例 |
| [facebook__sam-vit-huge](models/facebook__sam-vit-huge/README.md) | `COCO-2017` | 2 个实例点提示 | 244,645 个实例 |
| [facebook__sam-vit-large](models/facebook__sam-vit-large/README.md) | `COCO-2017` | 2 个实例点提示 | 244,645 个实例 |
| [facebook__sam2-hiera-large](models/facebook__sam2-hiera-large/README.md) | `DAVIS-2017` | 1 个完整视频 | 30 个视频；实际帧/对象数以包内协议为准 |
| [facebook__sam2-hiera-tiny](models/facebook__sam2-hiera-tiny/README.md) | `DAVIS-2017` | 1 个完整视频 | 30 个视频；实际帧/对象数以包内协议为准 |
| [facebook__sam2.1-hiera-large](models/facebook__sam2.1-hiera-large/README.md) | `DAVIS-2017` | 1 个完整视频 | 30 个视频；实际帧/对象数以包内协议为准 |
| [facebook__sam3](models/facebook__sam3/README.md) | `SACo-Gold` | 2 个MetaCLIP 查询 | 历史前向查询数 168,202；评分单元见 protocol.json |
| [facebook__sam3.1](models/facebook__sam3.1/README.md) | `DAVIS-2017` | 1 个完整视频 | 30 个视频；实际帧/对象数以包内协议为准 |
| [finegrain__finegrain-box-segmenter](models/finegrain__finegrain-box-segmenter/README.md) | `finegrain-product-masks-lite` | 2 个图像 | 120 个样本 |
| [wanglab__medsam-vit-base](models/wanglab__medsam-vit-base/README.md) | `FLARE22Train` | 1 个完整病例 | 病例0022、0025、0029、0040、0050；历史前向切片查询2,345 |
| [yonigozlan__EdgeTAM-hf](models/yonigozlan__EdgeTAM-hf/README.md) | `DAVIS-2017` | 1 个完整视频 | 30 个视频；实际帧/对象数以包内协议为准 |

默认沿用模型原配置，不把所有任务统一为图片 batch。项目主指标为公共评分器的 mIoU；详细提示与聚合规则见数据协议。历史验证和模型实现差异见各模型适配记录。

当前索引不包含另外三个尚未纳入本轮核验的实现。模型权重、数据和本地环境按需单独准备，不要求上传到代码仓库。
