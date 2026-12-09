# mozilla-ai/swimming-pool-detector 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/mozilla-ai-swimming-pool-detector/weights/`。

```bash
bash detection/run-s5000.sh 'mozilla-ai-swimming-pool-detector' "$GPU" smoke
```

使用发布者的 `model.pt` 和 `mozilla-ai/osm-swimming-pools` 官方 `val` 划分。验证集来自 Viana do Castelo，共 455 张 512×512 原图。 [模型与权重](https://huggingface.co/mozilla-ai/swimming-pool-detector/tree/2e02a9fe2c3a71fab1641fcfca816e9d466f42cc) · [固定版本数据集](https://huggingface.co/datasets/mozilla-ai/osm-swimming-pools/tree/3d8b97b8c11b8eb644273e1f244e2211f4f3d506)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 43.702802% | 80.592176% | 13.557844 ms/张 |

数据盘上的 `dataset/osm-swimming-pools/` 保存原始 `val.zip`、未重编码的原图和原始 YOLO 标签。转换为 COCO 像素坐标时，56 个越界框裁到图像边界，9 个零面积框不计分。全部 455 张图保留在评测中，共 531 个计分框。项目的 `detection/evaluate.py` 使用标准 COCO bbox 协议。

推理使用权重记录的 Ultralytics 8.3.85 和 512×512 输入。S5000 使用 MUSA FP32、batch=1、关闭 TF32，首图预热 20 次。平均耗时覆盖同步模型前向与检测头解码，排除读图、预处理、外部张量传输和 CPU NMS。NMS 使用置信度 0.001、IoU 0.7 和每图 300 框上限。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/mozilla-ai-swimming-pool-detector'
run="$model/result/osm_swimming_pools_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=7 python3 "$model/inference.py" --output-dir "$run" &&
    "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 5` 可验证入口。`--device cpu` 可运行 CPU 对照。需要从原档生成 COCO 标注时，用已有 Pillow 和 PyYAML 的 Python 执行 `"$score_python" "$model/prepare_dataset.py" dataset/osm-swimming-pools`。 [依赖清单](../../environment/ultralytics-8.3.85-cpuvision.txt)

本次产物包含预测、逐图计时、评分 JSON 和交付核验。前 5 张图的 CPU 与 MUSA 输出共匹配 173 个框，坐标分量最大绝对差为 0.000122 像素，置信度最大绝对差为 0.000001014。 [结果摘要](result/osm_swimming_pools_val_20261204T024400_918900248Z/summary.txt) · [评分 JSON](result/osm_swimming_pools_val_20261204T024400_918900248Z/standardized_detection/metrics.json) · [交付核验](result/osm_swimming_pools_val_20261204T024400_918900248Z/delivery_audit.json)
