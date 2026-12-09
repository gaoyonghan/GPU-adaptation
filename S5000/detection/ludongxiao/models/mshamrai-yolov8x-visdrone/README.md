# mshamrai/yolov8x-visdrone

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/mshamrai-yolov8x-visdrone/weights/`。

```bash
bash detection/run-s5000.sh 'mshamrai-yolov8x-visdrone' "$GPU" smoke
```

YOLOv8x VisDrone 检测模型。权重和配置来自[固定提交](https://huggingface.co/mshamrai/yolov8x-visdrone/tree/32ca8eff6df96e2356e2dd0cb2cc9dc5f466ce4d)。在 `weights/` 下运行 `sha256sum -c model_files.sha256` 可复核文件。

使用[Ultralytics 8.0.43 环境](../../environment/ultralytics-8.0.43.txt)，输入固定为 640 × 640 等比例填充，MUSA FP32 前向，CPU 执行 NMS。评分使用置信阈值 0.001、NMS IoU 0.7，每张图保留最多 1,000 个候选框。模型标签从 0～9 映射为 VisDrone 的 1～10。

## 运行

默认运行共享 COCO2017 推理。计算 VisDrone 检测指标时，在项目根目录执行下面的命令。数据保存在[共享验证集目录](../../../../dataset/visdrone2019-det-val/README.md)。

```bash
model='detection/ludongxiao/models/mshamrai-yolov8x-visdrone'
run="$model/result/visdrone2019_det_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --dataset dataset/visdrone2019-det-val --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## VisDrone2019 全量评测

北京时间 2026-11-17 09:55:03 完成，覆盖官方 DET-val 的 548 张图。沿用 VisDrone 的忽略区域重叠规则和项目 COCO bbox 评分协议（maxDets=100）。前向在 GPU 上同步计时，每次运行预热 20 次。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 27.634380% | 45.805261% | 23.324323 |

完整输出见[正式运行目录](result/visdrone2019_det_val_20261117T015356_647623362Z/)。项目默认数据集的[COCO2017 推理检查](result/coco2017_val_20261117T015356_647623362Z/)已覆盖 5,000 张图。COCO2017 的类别集合与 VisDrone 有差异，该运行用于核对预测格式和前向计时。
