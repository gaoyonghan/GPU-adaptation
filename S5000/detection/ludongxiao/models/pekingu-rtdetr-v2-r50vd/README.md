# PekingU/rtdetr_v2_r50vd 在 S5000 上的 COCO 2017 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/pekingu-rtdetr-v2-r50vd/weights/`。

```bash
bash detection/run-s5000.sh 'pekingu-rtdetr-v2-r50vd' "$GPU" smoke
```

使用发布的 `model.safetensors` 和图像处理器。权重 SHA-256 为 `3331d977dbc0c7a6cdae9ec0b0b6ad156eb6720d65b7cf0fa710dcc541d88d71`。 [固定模型修订](https://huggingface.co/PekingU/rtdetr_v2_r50vd/tree/282494075698cab9faa1096ae26856890030c817)

数据集为 **Microsoft COCO 2017 Object Detection 验证集（val2017）**，包含 5,000 张图和 80 类，使用官方 `instances_val2017.json`。 [COCO 检测评测](https://cocodataset.org/#detection-eval)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 53.406749% | 71.568361% | 25.429003 ms/张 |

推理环境使用 MTT S5000、MUSA FP32 和 Transformers 4.51.3，关闭 TF32。每张图按发布配置缩放到 640×640。每个分片以 batch=1 预热 20 次，再逐图同步测量完整模型前向。评分使用项目统一的 COCO bbox 协议。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
S5000_GPUS="4 5" bash 'detection/ludongxiao/models/pekingu-rtdetr-v2-r50vd/run_validation.sh'
```

[结果摘要](result/coco2017_val_20261205T014303_511525962Z/summary.txt) · [评分 JSON](result/coco2017_val_20261205T014303_511525962Z/standardized_detection/metrics.json) · [逐图计时](result/coco2017_val_20261205T014303_511525962Z/forward_timings.csv) · [核验记录](result/coco2017_val_20261205T014303_511525962Z/delivery_audit.json)
