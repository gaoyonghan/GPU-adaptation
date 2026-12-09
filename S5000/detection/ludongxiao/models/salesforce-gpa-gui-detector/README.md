# Salesforce/GPA-GUI-Detector

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/salesforce-gpa-gui-detector/weights/`。

```bash
bash detection/run-s5000.sh 'salesforce-gpa-gui-detector' "$GPU" smoke
```

模型用于检测界面中的可交互元素。官方权重的类别为 `0: icon`。模型说明和参数示例见 [Salesforce 模型卡](https://huggingface.co/Salesforce/GPA-GUI-Detector)。

## 权重与环境

- `weights/model.pt` 来自 [固定权重提交](https://huggingface.co/Salesforce/GPA-GUI-Detector/blob/2115c3ca5af391708dcc11e7cb765690b911c72a/model.pt)。在 `weights/` 下执行 `sha256sum -c model_files.sha256` 可复核权重。
- S5000 使用共享 MUSA Python 环境和已有的 Ultralytics 8.3.202 依赖组合，见[环境说明](../../environment/README.md)。
- 推理参数取模型卡的示例，即 `imgsz=640`、`conf=0.05`、`iou=0.7`。每张最多输出 300 个框。MUSA 以 FP32 执行前向，CPU 执行 NMS。

## 运行

从项目根目录执行。默认处理共享 COCO2017 `val2017` 的 5,000 张图，加 `--limit 12` 可验证入口。

```bash
model='detection/ludongxiao/models/salesforce-gpa-gui-detector'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run"
```

`result/<run-id>/` 保存 `predictions.json`、`run.json`、`inference_output.json`、`forward_timings.csv` 和 `model_info.json`。预测框使用原图像素 `xywh`。

COCO2017 官方标注没有 `icon` 类别，本次无法计算 AP 或 AP50。拿到覆盖本次图片且匹配类别的 COCO 格式标注后，在推理命令中加 `--annotations <标注文件>`，再用 [统一评测入口](../../../README.md) 的 `evaluate.py --run-dir "$run"` 评分。

## 已验证的 S5000 结果

全量推理结束于北京时间 2026-11-17 08:08:36。运行记录见 [结果目录](result/coco2017_val_20261117T000650_870419309Z/)。

| 图片数 | 预测框数 | 平均 GPU 前向（ms/张） | AP | AP50 |
|---:|---:|---:|---|---|
| 5,000 | 15,321 | 15.091541 | 缺少匹配标注 | 缺少匹配标注 |

GPU 前向在调用模型前后同步计时，预热 20 次。图片读入、预处理、数据传输和 NMS 不计入前向时间。

GPU 前向总耗时 75.457706 秒，P50 为 15.252511 ms/张，P95 为 15.690333 ms/张，按 GPU 前向时间计算的吞吐量为 66.262285 张/秒。

小样本验证比较了 S5000 输出与权重原生 Ultralytics 8.4.16 的 CPU 输出。12 张图得到的 40 个预测框逐一对应。坐标和分数的最大绝对差值见[对照记录](result/smoke_20261117T000621_292238987Z/reference_comparison.json)。

## TargetFinder Legacy 评测

第三方公开桌面 GUI 测试集位于 `dataset/targetfinder-legacy/`，含 71 张截图和用于评分的 4,176 个可交互控件标注。原始类别和单类映射见[数据集说明](../../../../dataset/targetfinder-legacy/README.md)。

```bash
model='detection/ludongxiao/models/salesforce-gpa-gui-detector'
run="$model/result/targetfinder_legacy_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --dataset dataset/targetfinder-legacy --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 35.590138% | 63.575900% | 14.942900 |

通过统一 COCO bbox 评测计算 AP 和 AP50。分数的范围是该测试集的单类可交互控件。FP32 前向在 MUSA 上同步计时，预热 20 次。完整记录见[结果目录](result/targetfinder_legacy_20261117T003040_695173890Z/)。
