# unity/inference-engine-blaze-face

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/unity-inference-engine-blaze-face/weights/`。

```bash
bash detection/run-s5000.sh 'unity-inference-engine-blaze-face' "$GPU" smoke
```

权重位于 weights/blaze_face_short_range.onnx。该目录保留了模型原有的权重辅助文件。

默认使用共享 COCO 2017 `val2017`（5,000 张）。从项目根目录执行：

```bash
model='detection/ludongxiao/models/unity-inference-engine-blaze-face'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python='../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10'
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run" &&
    "$score_python" detection/evaluate.py --run-dir "$run"
```

加 `--limit 2` 可验证入口。结果目录保存 `predictions.json`、`run.json`、`forward_timings.csv` 和 `inference_output.json`。有匹配标注时，推理入口生成 `standardized_detection/`；用通用评测运行后可在该目录查看 `metrics.json`，并在结果目录查看 `evaluation_summary.json`。

默认使用共享的 `dataset/coco2017_faces.json` 人脸补充标注，可以直接运行通用评测。COCO 官方类别表不含 `face`。

历史评测位于 `result/history/`。见[目标检测运行及评测说明](../../../README.md)和[环境说明](../../environment/README.md)。
