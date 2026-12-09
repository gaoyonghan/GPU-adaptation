# keremberke/yolov8n-table-extraction

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8n-table-extraction/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8n-table-extraction' "$GPU" smoke
```

[原作者权重](https://huggingface.co/keremberke/yolov8n-table-extraction/tree/e41c55d05c56d04a8bc0b646d4e9bedb1c6f249f)使用两个表格检测类别。0 对应有边框表格 bordered，1 对应无边框表格 borderless。权重及原始配置保存在 weights/，在该目录运行 sha256sum -c model_files.sha256 可复核。

[推理环境](../../environment/ultralytics-8.0.21.txt)使用作者指定的 Ultralytics 8.0.21。S5000 前向使用 MUSA FP32、单张 640 × 640 等比例填充。CPU NMS 使用置信阈值 0.001、IoU 0.7、多标签及最多 300 个候选。该环境支持模型目录下独立的 Ultralytics 设置，关闭同步。

## 运行

在项目根目录运行。模型入口默认使用 COCO2017，计算表格检测指标时选择作者验证集。

```bash
model='detection/ludongxiao/models/keremberke-yolov8n-table-extraction'
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py"
run="$model/result/table_extraction_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --dataset dataset/keremberke-table-extraction-val --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## 官方验证集评测

北京时间 2026-11-17 10:47:01 完成。先跑完 COCO2017 的 5,000 张验证图，统一评测确认 COCO2017 标注缺少 bordered 与 borderless。正式评分采用[作者的完整验证集](../../../../dataset/keremberke-table-extraction-val/README.md)，包括 70 张图片和 109 个表格框。评测使用项目统一 COCO bbox 协议。前向时间为预热 20 次后的逐图 GPU 同步计时均值。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 90.353993% | 96.046950% | 6.519627 |

[作者验证集运行](result/table_extraction_val_20261117T024650_630054108Z/)包含[评分 JSON](result/table_extraction_val_20261117T024650_630054108Z/standardized_detection/metrics.json)、预测文件和逐图计时。[COCO2017 运行](result/coco2017_val_20261117T024443_693924410Z/)保存推理结果与评测日志。
