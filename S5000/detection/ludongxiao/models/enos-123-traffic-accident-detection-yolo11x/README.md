# Enos-123/traffic-accident-detection-yolo11x

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/enos-123-traffic-accident-detection-yolo11x/weights/`。

```bash
bash detection/run-s5000.sh 'enos-123-traffic-accident-detection-yolo11x' "$GPU" smoke
```

使用作者发布的 epoch61.pt，类别为 accident 和 vehicle。权重的训练配置指向 Traffic-Accident-Detection-1，并记录输入边长 512。S5000 使用 512×512 单张输入、MUSA FP32 和 CPU NMS，置信阈值 0.001，NMS IoU 0.70。[模型权重](https://huggingface.co/Enos-123/traffic-accident-detection-yolo11x/blob/cdc556d278e00273fc3af373051b0df2fb7c7f1e/weights/epoch61.pt)

## 原验证集

模型卡给出的 Roboflow 数据集名称、权重中的 v1 数据集目录，以及公开版本页面上的两个类别均相符。该版本的 valid 划分包含 295 张图。COCO2017 缺少 accident 框标注。下载该版本的 COCO JSON ZIP，导入脚本会把 valid 图像和标签保存到与 coco2017 同级的 dataset/roboflow-traffic-accident-detection-v1-val。[Roboflow Traffic Accident Detection v1](https://universe.roboflow.com/hilmantm/traffic-accident-detection/dataset/1)

在 S5000 项目根目录运行下列命令，将 /path/to/roboflow-coco.zip 换成原数据集 ZIP 的服务器路径。

~~~bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/enos-123-traffic-accident-detection-yolo11x'
py='/home/ecs-user/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10'
"$py" "$model/inference/prepare_validation.py" '/path/to/roboflow-coco.zip'
run="$model/result/roboflow_v1_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run" &&
  "$py" detection/evaluate.py --run-dir "$run"
~~~

## Roboflow v1 全量评测

北京时间 2026-11-17 17:05:20 完成。使用原验证集全部 295 张图和 1,007 个标注框，涵盖 accident 与 vehicle 两类。统一脚本使用 COCO bbox 协议。前向时间使用 MUSA 同步计时，单张输入，预热 20 次。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 54.062869% | 76.328344% | 29.103959 |

本次运行保存评分、预测和逐图前向时间。[评分 JSON](result/roboflow_v1_val_20261117T090457_787599827Z/standardized_detection/metrics.json) · [预测 JSON](result/roboflow_v1_val_20261117T090457_787599827Z/predictions.json) · [逐图计时](result/roboflow_v1_val_20261117T090457_787599827Z/forward_timings.csv)
