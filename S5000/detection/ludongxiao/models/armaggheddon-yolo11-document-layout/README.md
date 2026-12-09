# Armaggheddon/yolo11-document-layout

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/armaggheddon-yolo11-document-layout/weights/`。

```bash
bash detection/run-s5000.sh 'armaggheddon-yolo11-document-layout' "$GPU" smoke
```

权重位于 weights/yolo11n_doc_layout.pt。该目录保留了模型原有的权重辅助文件。

默认使用共享 COCO 2017 `val2017`（5,000 张）。从项目根目录执行：

```bash
model='detection/ludongxiao/models/armaggheddon-yolo11-document-layout'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run"
```

加 `--limit 2` 可验证入口。结果目录保存 `predictions.json`、`run.json`、`forward_timings.csv` 和 `inference_output.json`。有匹配标注时，推理入口生成 `standardized_detection/`；用通用评测运行后可在该目录查看 `metrics.json`，并在结果目录查看 `evaluation_summary.json`。

COCO 2017 官方标注不覆盖本模型原有类别。默认推理会保存预测和计时，清单标记为不可评分。要计算 AP 和 AP50，请在推理时加 `--annotations <COCO格式标注.json>`，提供与本模型类别及同批 COCO 图片匹配的真实标注，再运行通用评测。

历史评测位于 `result/history/`。见[目标检测运行及评测说明](../../../README.md)和[环境说明](../../environment/README.md)。
