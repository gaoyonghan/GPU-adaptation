# Aryn Deformable DETR 在 S5000 上的 DocLayNet 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/aryn-deformable-detr-doclaynet/weights/`。

```bash
bash detection/run-s5000.sh 'aryn-deformable-detr-doclaynet' "$GPU" smoke
```

使用 `Aryn/deformable-detr-DocLayNet` 的 `model.safetensors`，仓库修订为 `d5503a90ae08dd43565de6984a5dd7924cad2400`，权重 SHA-256 为 `e3861d34685d3b36e5f38370597daf98fb2f98a852cfa5c125035057ded06809`。 [原始权重](https://huggingface.co/Aryn/deformable-detr-DocLayNet/tree/d5503a90ae08dd43565de6984a5dd7924cad2400)

评测采用 **ICDAR 2023 DocLayNet Competition 官方比赛测试集**，即 *ICDAR 2023 Competition on Robust Layout Segmentation in Corporate Documents* 的完整 498 页。原图是 1025×1025 PNG，覆盖 11 类、9,158 个标注框。结果按全部页面合并计算 COCO bbox AP。官方比赛需先按四个文档域分别评分再求平均，公开包没有逐页域映射。 [数据与比赛协议](https://ds4sd.github.io/icdar23-doclaynet/task/)

| 框 AP（IoU 0.50–0.95） | 框 AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 59.782174% | 78.053991% | 60.694297 ms/页 |

原始标注保存在 `dataset/doclaynet-icdar2023-competition/coco.original.json`。评分用 COCO 文件将标注 ID 加 1，以避开 COCOeval 的未匹配保留值 0。第 101 号页面的原标注 ID 1749 有一处反向页脚框，依据官方轮廓从 `[508, 577, -346, 17]` 校正为 `[162, 577, 346, 17]`。图像、类别和标注面积沿用源文件。所有 PNG 均已逐页比对官方图片包和标注包中的字节，并复核了数据盘上提取文件的 SHA-256。

使用原始图像处理器将页面缩放到 800×800。在 MUSA FP32、batch=1、关闭 TF32 条件下首图预热 20 次，逐页同步计时仅覆盖模型前向，不含读图、预处理、传输和后处理。多尺度可变形注意力使用原生 PyTorch `grid_sample`。两阶段候选生成以整数比较实现原有的 0.01 与 0.99 严格边界。修正后，第 1 号页的候选有效性和 Top-200 候选集与 CPU 一致。前 5 页的 500 个预测框均与 CPU 逐类匹配，坐标分量最大绝对差为 0.005066 像素。

原生后处理取每页置信度最高的 100 个输出，移除 `N/A`，其余 11 类与官方类别 ID 一一对应。项目统一评测器按 COCO bbox 协议评分，`maxDets=[1,10,100]`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/aryn-deformable-detr-doclaynet'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 6 的 S5000 和项目已有的 `transformers-4.51.3-timm-cpuvision` 环境。传入新运行目录后，可加 `--limit 5` 或 `--device cpu`。官方归档及其校验值记录在共享数据目录的 `archives/` 和 `provenance.json`。

[结果摘要](result/doclaynet_icdar2023_test_20261204T134749_485641795Z/summary.txt) · [评分 JSON](result/doclaynet_icdar2023_test_20261204T134749_485641795Z/standardized_detection/metrics.json) · [交付核验](result/doclaynet_icdar2023_test_20261204T134749_485641795Z/delivery_audit.json)
