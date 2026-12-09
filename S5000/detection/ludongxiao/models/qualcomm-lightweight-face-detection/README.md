# Qualcomm Lightweight Face Detection 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/qualcomm-lightweight-face-detection/weights/`。

```bash
bash detection/run-s5000.sh 'qualcomm-lightweight-face-detection' "$GPU" smoke
```

使用 Qualcomm 发布的 FaceDetLite 网络和原始 FP32 PyTorch 权重。全量数据为共享 `dataset/wider_face/val/` 的 3,226 张图片，包含 39,112 个有效人脸框和 585 个 COCO crowd 忽略框。正式评分使用原有 `detection/evaluate.py`，输出 COCO bbox AP 和 AP50。 [Qualcomm 模型](https://aihub.qualcomm.com/models/face_det_lite) · [WIDER FACE 数据说明](../../../../dataset/wider_face/README.md)

| AP（IoU 0.50–0.95） | AP50 | 平均前向（ms/张） |
|---:|---:|---:|
| 16.466881% | 35.879003% | 4.514186 |

共输出 223,176 个预测框，同步前向累计 14.562764 秒。已核对 3,226 张图的预测范围与逐图计时覆盖，并通过标注和权重的 SHA-256 校验。

## 权重与运行方式

- PyTorch 权重为 `weights/QFD_V3_superlite_060525_50_pickled.pt`，资产版本 3，SHA-256 为 `7fb1101957f9518fcd7889ab9f558ad058f265cb6d30d2e08184fa71f0bf8f1e`。网络源自 AI Hub Models `v0.68.0`。部署复用官方 `layers.py`，用局部 `network.py` 连接同一网络和原始参数。 [官方权重](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/face_det_lite/v3/QFD_V3_superlite_060525_50_pickled.pt) · [官方源码](https://github.com/qualcomm/ai-hub-models/tree/v0.68.0/src/qai_hub_models/models/face_det_lite)
- 实际前向使用 PyTorch/MUSA，输入为 `[1,1,480,640]` FP32。按 Qualcomm 示例的灰度系数将 RGB 转为灰度，再等比例双线性缩放并居中补零。保留图内像素标准化、原始热图、框偏移量和关键点三个输出头。
- CPU 后处理使用一次 sigmoid、3×3 热图局部峰值、前 2,000 个候选和 stride 8 框解码。NMS 保留 Qualcomm 的 IoU 0.2 和右下边界包含像素的约定；框在输入范围允许时按原评估器扩张约 10%。置信度下限采用此前统一 AP 评测所用的 0.001，作者评估器默认值为 0.55。评分时 `maxDets=[1,10,100]`。模型人脸类别映射到 COCO `category_id=1`。
- batch=1，关闭 TF32，首图预热 20 次。MUSA 同步前向计时包含三个输出头，排除读图、预处理、传输、框解码、NMS、写盘和评分。

## 数值验证

官方 `v0.68.0` Universal ONNX float 随部署保存在 `weights/face_det_lite-onnx-float/`，参考 ORT 使用 CPUExecutionProvider。5 张 WIDER FACE 图的 Torch CPU、MUSA 与 ONNX 三个输出均通过验证，MUSA 与 ONNX 的 NMS 后框数逐图一致；匹配框坐标最大差异为 0.003819 输入像素，置信度最大差异为约 `1.11e-6`。详见 `result/runtime_validation.json`。 [官方 ONNX 资产](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/face_det_lite/releases/v0.68.0/face_det_lite-onnx-float.zip)

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/qualcomm-lightweight-face-detection'
run="$model/result/wider_face_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
  "$score_python" detection/evaluate.py --run-dir "$run"
```

本次全量运行使用物理卡 4。`--limit 5` 可验证入口，`--dataset` 可指定包含 `images/` 和 `annotations.json` 的数据根目录。已登记共享 PyTorch/MUSA 与 CPU TorchVision 环境；同一环境中的 ONNX Runtime 用于参考验证。 [依赖清单](../../environment/onnx-1.18.0-ort-1.22.1-cpuvision.txt)

本次结果在 `result/wider_face_val_20261203T140254_985767485Z/`。`summary.txt` 汇总指标，`predictions.json` 和 `forward_timings.csv` 分别保存原图像素 `xywh` 框和逐图计时。`run.json` 和 `model_info.json` 记录运行参数。统一评分输出 `standardized_detection/metrics.json` 和 `evaluation_summary.json`，全量覆盖、预测格式和校验值记录于 `delivery_audit.json`。
