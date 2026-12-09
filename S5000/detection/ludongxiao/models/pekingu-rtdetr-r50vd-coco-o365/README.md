# PekingU/rtdetr_r50vd_coco_o365

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/pekingu-rtdetr-r50vd-coco-o365/weights/`。

```bash
bash detection/run-s5000.sh 'pekingu-rtdetr-r50vd-coco-o365' "$GPU" smoke
```

RT-DETR R50vd 的 Objects365 预训练、COCO 微调版本。权重及配置来自[固定提交](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365/tree/457857cec8ac28ddede40ecee9eed2beca321af8)。在 weights/ 中运行 sha256sum -c model_files.sha256 可核对原始文件。

S5000 使用共享 MUSA Python、Transformers 4.51.3 和 CPU TorchVision 依赖，环境清单见[环境说明](../../environment/README.md)。模型前向使用 MUSA FP32。原发布的图像处理器将输入缩放到 640 × 640。后处理在 CPU 上保留原生的 300 个最高分候选框，无需 NMS。类别映射经过检查，80 个连续模型标签对应 COCO 官方类别 ID。

从项目根目录运行。默认读取共享 COCO2017 val2017 的 5,000 张图片。加 --limit 8 可验证推理与评测命令。

```bash
model='detection/ludongxiao/models/pekingu-rtdetr-r50vd-coco-o365'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

模型保存 COCO 格式预测、计时 CSV、标准化评分包和运行记录。评分结果见本次运行目录的 standardized_detection/metrics.json。GPU 前向耗时在每张图的模型调用前后同步计时，默认预热 20 次。

## COCO2017 全量评测

S5000 于北京时间 2026-11-17 08:46:06 完成评分。共处理 5,000 张图，使用 COCO2017 官方标注。结果见[本次运行目录](result/coco2017_val_20261117T004117_998638733Z/)。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 55.250017% | 73.383162% | 25.516149 |

8 张图的 S5000 前向输出与 CPU 参考结果通过[小样本对照](result/smoke_20261117T004050_368213840Z/cpu_reference_comparison.json)。
