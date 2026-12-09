# YOLO11s 害虫检测在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/underdogquality-yolo11s-pest-detection/weights/`。

```bash
bash detection/run-s5000.sh 'underdogquality-yolo11s-pest-detection' "$GPU" smoke
```

使用 `underdogquality/yolo11s-pest-detection` 的原始 `best.pt`，修订为 `b64a9302e50ae089e52b770fe0d054ac77c1c3d8`，SHA-256 为 `810f0df179aec54f5d9762a11df4a147ff87ef79ca46649151914eeed260237f`。 [模型与权重](https://huggingface.co/underdogquality/yolo11s-pest-detection/tree/b64a9302e50ae089e52b770fe0d054ac77c1c3d8)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 82.899469% | 95.387966% | 9.269071 ms/张 |

数据来自 M2DETR 作者发布的 COCO 格式 IP102 v2。完整 `test` 划分包括 3,798 张原图和 4,444 个标注框。保留发布版的 `instances_test.json` 与原图字节，在数据盘 `dataset/ip102-detection-coco/` 保存校验清单。模型、COCO 标注和 IP102 作者的类别清单共 102 类，名称逐项一致，模型类别 0–101 映射到 COCO 类别 1–102。测试集中有 96 类带标注，AP 和 AP50 按这些类别汇总。模型发布资料仅给出训练和验证数据的本地路径，与公开测试集的样本重叠情况未知。 [COCO 格式发布版](https://zenodo.org/records/15546419) · [IP102 类别清单](https://github.com/xpwu95/IP102/blob/master/classes.txt)

推理使用权重记录的 Ultralytics 8.3.112，输入按模型卡推理示例设为 640×640。权重记录的末次训练尺寸为 896×896。S5000 使用 MUSA FP32、batch=1、关闭 TF32，首图预热 20 次。逐图同步前向包括检测头解码，排除读图、预处理、张量传输、CPU NMS 和评分。NMS 置信度下限 0.001、IoU 0.7、每图上限 300 框。评分采用项目统一 COCO bbox 协议。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/underdogquality-yolo11s-pest-detection'
run="$model/result/ip102_detection_coco_test_$(date -u +%Y%m%dT%H%M%S_%NZ)"
score_python="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py" --output-dir "$run" &&
    "$score_python" detection/evaluate.py --run-dir "$run"
```

`--limit 5` 可验证入口。`--device cpu` 运行 CPU 对照。前 5 张图的 CPU 和 MUSA 输出共匹配 15 个预测框，坐标分量最大绝对差为 0.000135 像素。 [依赖清单](../../environment/ultralytics-8.3.112-cpuvision.txt)

本次产物包含原图像素 `xywh` 预测、逐图计时、标准评分 JSON 和交付核验。 [结果摘要](result/ip102_detection_coco_test_20261204T032110_100157658Z/summary.txt) · [评分 JSON](result/ip102_detection_coco_test_20261204T032110_100157658Z/standardized_detection/metrics.json) · [交付核验](result/ip102_detection_coco_test_20261204T032110_100157658Z/delivery_audit.json)
