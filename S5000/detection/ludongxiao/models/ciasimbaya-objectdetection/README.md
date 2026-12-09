# ciasimbaya/ObjectDetection：S5000 部署

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/ciasimbaya-objectdetection/weights/`。

```bash
bash detection/run-s5000.sh 'ciasimbaya-objectdetection' "$GPU" smoke
```

已在 S5000 上对 **COCO2017 val2017 全部 5000 张图、80 个类别和 36781 条官方标注**完成原始模型推理及统一评分。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 44.912680% | 64.720608% | 59.293943 |

累计同步前向 296.469716275 秒，实际计时 5000 张。FP32、batch=1，卷积和矩阵乘法 TF32 均关闭。真实首图预热 20 次并排除；逐图同步计时包括 ResNet101-DC5、Transformer 与预测头前向，排除读图、CPU 预处理、传输、CPU softmax/框后处理、评分和保存。

## 模型与输入输出

使用发布者原始 `pytorch_model.bin`，固定 revision `6c6e713f620ab5b653f8426a202eaa1c61feefcf`，SHA256 `7bd3d719aaea1dc63844e7ced0c820fa5e4cc7b041beea54f18559a88717f287`。原生 Transformers **4.51.3** `DetrForObjectDetection`，timm **1.0.15**，eager attention；保持 ResNet101、dilation=True、output_stride=16 的 DC5 结构，6 层编码器、6 层解码器、100 queries。未训练、量化或替换权重，未修改原生模型源码。

配置显式设置 `use_pretrained_backbone=False`，全部模型和骨干参数由上述完整 checkpoint 提供，不额外下载 ImageNet 权重。旧 checkpoint 中 **4 个 FrozenBatchNorm `num_batches_tracked` 计数器**由官方模块兼容逻辑忽略；这些是训练批次计数器，所有实际参数和运行统计量均完整加载，没有其他缺失、意外或形状不匹配项。具体名称保存在 `model_info.json` 的 `discarded_frozen_batchnorm_counters`。

原生 `DetrImageProcessor` 使用 CPU PIL/NumPy：转 RGB，PIL 双线性等比例 resize，目标短边 800、长边上限 1333，/255 后按 ImageNet mean=[0.485,0.456,0.406]、std=[0.229,0.224,0.225] 归一化。batch=1，`do_pad=False`，原生模型自动构造全1 mask，与单张图原生 padding 等价；长边上限可能使最终短边小于800。输入保持原始宽高比。

输出保留原始 `[1,100,92]` logits 和 `[1,100,4]` 归一化 cxcywh 框：对92个输出做 softmax，去掉最后的 no-object，每个 query 选择得分最高的前景类别，阈值0，随后过滤 `N/A` 槽位；框转换为 xyxy 并缩放至原图尺寸，无 NMS。91个前景槽位中的80个有效类别名称与官方 COCO80 逐项一致，直接保留原始稀疏 category ID。

## 评分与证据

评分使用未修改的统一 `detection/evaluate.py`，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox：IoU0.50～0.95、步长0.05、101 recall点、maxDets=[1,10,100]。完整官方标注及全部图片记录保持原样。

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/ciasimbaya-objectdetection`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/ciasimbaya-objectdetection/result/coco2017_val_20261124T135230_988254Z/summary.txt'
```

本次结果位于 `result/coco2017_val_20261124T135230_988254Z/`：`run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、`standardized_detection/`、`summary.txt` 和 `delivery_audit.json`。标准 bundle 保存原始标注、预测、评分协议与对应 SHA256。交付审计确认5000张图完整覆盖、80类映射正确、36781条标注整体保持、逐图计时汇总一致，以及评分脚本未变。

`result/runtime_validation.json` 保存三张真实 COCO 图的 CPU/MUSA FP32 原始 logits 与框对照，均通过。`evaluation_sources/` 保存入口、适配器、审计脚本、配置、原始文件清单、可用环境证据和上游 DETR/timm 源码；`source_sha256.json` 记录逐文件 SHA256。

## 重新运行

每次自动创建独立结果目录，在项目根目录执行：

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/ciasimbaya-objectdetection'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

将入口最后输出的本次目录传给统一评分脚本：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

环境已登记在 `detection/ludongxiao/environment/model_environment.csv`，复用 `transformers-4.51.3-timm-cpuvision`。基础 PyTorch/torch_musa 为2.11.0.post2+musa5.2.0。本次使用物理 GPU 4，重新运行时选择空闲设备。

来源：[发布模型及固定文件](https://huggingface.co/ciasimbaya/ObjectDetection/tree/6c6e713f620ab5b653f8426a202eaa1c61feefcf)、该环境未修改的 Transformers 4.51.3 DETR 与 timm 1.0.15 实现。发布配置和文件哈希保存在 `weights/`。
