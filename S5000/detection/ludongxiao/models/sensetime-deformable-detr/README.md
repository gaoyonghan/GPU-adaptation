# SenseTime Deformable DETR 在 S5000 上的 COCO 2017 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/sensetime-deformable-detr/weights/`。

```bash
bash detection/run-s5000.sh 'sensetime-deformable-detr' "$GPU" smoke
```

使用 `SenseTime/deformable-detr` 发布的 ResNet-50 检查点和图像处理配置。权重 SHA-256 为 `caf1e3e61283c6ce35cd2d9adaa7033cf40997d4dfe434003bcdb9085cc8cf9b`。 [模型与固定修订](https://huggingface.co/SenseTime/deformable-detr/tree/83ecd26945199939cb82806f988debdb71e6f43e)

数据集为 **Microsoft COCO 2017 Object Detection 验证集（val2017）**，共 5,000 张图和 80 类。使用官方 `instances_val2017.json`，项目统一评测器通过 `pycocotools.COCOeval` 计算 bbox AP（IoU 0.50–0.95）和 AP50。 [COCO 检测评测](https://cocodataset.org/#detection-eval)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 44.535531% | 63.666627% | 73.607320 ms/张 |

原生图像处理器按短边 800、长边上限 1,333 等比例缩放，并使用发布配置的归一化参数。检查点有 300 个查询。原生解码对分类分数取前 100 个候选，移除 `N/A` 标签，再转换为 COCO 原图坐标。评分使用 `maxDets=[1,10,100]`。

推理使用 Transformers 4.51.3、MUSA FP32 和原生 PyTorch 可变形注意力，关闭 TF32。检查点里的四个 `num_batches_tracked` 是训练计数，Frozen BatchNorm 使用保存的统计量。每卡以 batch=1 预热 20 次，再在每张图的模型调用前后同步 GPU。计时仅覆盖完整模型前向。

逐图计时覆盖 5,000 个唯一图像 ID。抽查图像 ID 139、776 和 885 的 30 个高分检测，CPU 与 MUSA 按同类匹配的最小框 IoU 为 0.999994。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/sensetime-deformable-detr'
bash "$model/run_validation.sh"
```

脚本默认用物理编号 4、5、6、7 的 S5000，可设置 `S5000_GPUS` 指定空闲 GPU。运行目录内保存 COCO 标注、预测、逐图计时和评分结果。

[结果摘要](result/coco2017_val_20261205T015921_417971723Z/summary.txt) · [评分 JSON](result/coco2017_val_20261205T015921_417971723Z/standardized_detection/metrics.json) · [逐图计时](result/coco2017_val_20261205T015921_417971723Z/forward_timings.csv) · [交付核验](result/coco2017_val_20261205T015921_417971723Z/delivery_audit.json)
