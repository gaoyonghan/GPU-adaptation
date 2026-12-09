# MidnightRunner/Ultralytics 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/midnightrunner-ultralytics/weights/`。

```bash
bash detection/run-s5000.sh 'midnightrunner-ultralytics' "$GPU" smoke
```

使用上游 `bbox/face_yolov8n_v2.pt` 运行 WIDER FACE val 的全部 **3,226 张**图片，生成 **223,436 个**人脸预测框。

| AP（IoU 0.50–0.95） | AP50 | 平均前向（ms/张） |
|---:|---:|---:|
| 32.728832% | 58.331359% | 6.446171 |

## 权重、数据和计时

- 上游修订 `b2121b71f6199e5ec9dc70ab534010b1019ccd7e`。原始权重保存在 `weights/face_yolov8n_v2.pt`，SHA-256 为 `1e561e2edfcc99d815c8489d3770fef52b8d46325de70d0a96f3950ec05a9023`。权重记录的训练版本为 Ultralytics 8.0.89，本次加载使用 Ultralytics 8.3.228。[上游 bbox 权重](https://huggingface.co/MidnightRunner/Ultralytics/tree/main/bbox)
- 共享数据为项目根目录下的 `dataset/wider_face/val/`。39,112 个有效框、585 个 COCO crowd 忽略框，模型的 `face` 类别 0 映射到 COCO 类别 1。评分使用原有 `detection/evaluate.py`，采取 COCO bbox AP 和 AP50，`maxDets=[1,10,100]`。[数据说明](../../../../dataset/wider_face/README.md)
- 输入用 640×640 LetterBox，batch=1，FP32，关闭 TF32。模型前向及检测头解码运行在 MUSA，CPU 上应用原版 Ultralytics NMS（置信度 0.001、NMS IoU 0.7、最多保留 300 框）。首图预热 20 次。前向计时排除读图、预处理、数据传输、NMS、坐标还原、写盘和评分。
- 5 张真实验证图的 CPU/MUSA 预测框数量逐图一致，匹配框坐标最大误差为 `0.000244140625` 像素，置信度最大误差为 `1.2814998626708984e-06`。见 `result/runtime_validation.json`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/midnightrunner-ultralytics'
run="$model/result/wider_face_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

`MUSA_VISIBLE_DEVICES=4` 是本次使用的物理卡号，复跑时可换成空闲卡。入口默认使用 S5000 的 MUSA Python 和已登记的 `ultralytics-8.3.228-cpuvision` 环境。可用 `--limit 5` 做小样本检查，`--dataset` 指向包含 `images/` 和 `annotations.json` 的数据目录。环境见 [依赖清单](../../environment/ultralytics-8.3.228-cpuvision.txt)。

本次结果在 `result/wider_face_val_20261203T134223_015278205Z/`。`summary.txt` 汇总主指标，`predictions.json` 保存原图像素 `xywh` 框和置信度，`forward_timings.csv` 保存逐图计时，`run.json` 和 `model_info.json` 记录运行与权重配置。`inference_output.json` 指向标准评分目录 `standardized_detection/`，其中的 `metrics.json` 和结果目录中的 `evaluation_summary.json` 保存评分结果。`delivery_audit.json` 记录全量图片覆盖、计时、预测与标注校验。
