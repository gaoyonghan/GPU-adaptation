# Ultralytics/YOLO11 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/ultralytics-yolo11/weights/`。

```bash
bash detection/run-s5000.sh 'ultralytics-yolo11' "$GPU" smoke
```

使用 `yolo11n.pt`，SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。 [官方检查点](https://huggingface.co/Ultralytics/YOLO11/blob/8b8ac7d1fae7468f85dbf89670dd66f41f485aab/yolo11n.pt)

评测使用 **Microsoft COCO 2017 Object Detection 验证集（val2017）** 全部 5,000 张图与 80 类，使用 COCO bbox 协议评分。 [COCO 评测说明](https://cocodataset.org/#detection-eval)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 39.396933% | 55.222424% | 6.043412 ms/张 |

使用 Ultralytics 8.4.113 的矩形验证预处理和类别感知 NMS（IoU 0.7）。采用 MUSA FP32、batch=1，关闭 TF32，预热 20 次后逐图同步测量模型前向。

```bash
cd '/mnt/data/model inference for GPU adaptation'
MUSA_VISIBLE_DEVICES=4 bash detection/ludongxiao/models/ultralytics-yolo11/run_validation.sh
```

[评分明细](result/coco2017_val_20261206T010604_286873900Z/standardized_detection/metrics.json) · [逐图计时](result/coco2017_val_20261206T010604_286873900Z/forward_timings.csv) · [交付核验](result/coco2017_val_20261206T010604_286873900Z/delivery_audit.json)
