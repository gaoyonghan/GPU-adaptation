# Piero2411/YOLOV8s-Barcode-Detection

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/piero2411-yolov8s-barcode-detection/weights/`。

```bash
bash detection/run-s5000.sh 'piero2411-yolov8s-barcode-detection' "$GPU" smoke
```

S5000 使用 **Dynamsoft Verified Collection 合成外部检测测试集（Dynamsoft-barcode-qrcode-external-test）**。标注来自桶内的 `annotations/instances_test.json`，共 3,076 张图、4,036 个框，含 200 张无标注背景图。图像 ID、标注与 COCO 边界框评分规则已和同学的 A100 记录核对。

| COCO AP (%) | AP50 (%) | 平均同步前向 (ms/图) |
|---:|---:|---:|
| 40.768569 | 82.647902 | 9.712454 |

在模型目录执行 `MUSA_VISIBLE_DEVICES=5 bash run_validation.sh` 可复跑。 [本次评测核验](result/s5000_synthetic_20261207T050331Z/rerun_audit.json)
