# RyanJames/yolo12l-person-seg

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/ryanjames-yolo12l-person-seg/weights/`。

```bash
bash detection/run-s5000.sh 'ryanjames-yolo12l-person-seg' "$GPU" smoke
```

[作者推荐的扩展权重](https://huggingface.co/RyanJames/yolo12l-person-seg/tree/f646b9fa880bd3bf33c5c6af30f4aae66acd2840)为 yolo12l-person-seg-extended.pt。权重、结构及许可证保存在 weights/，可在该目录运行 sha256sum -c model_files.sha256 核验。检查点的类别 0 使用名称 item，模型按作者定义映射到 COCO 类别 1 person。

[推理环境](../../environment/ultralytics-8.4.21.txt)使用 Ultralytics 8.4.21。输入为 640 × 640 等比例填充，S5000 使用 MUSA FP32，并运行完整网络及原有分割头。CPU 边框 NMS 使用置信度阈值 0.001、IoU 阈值 0.7，每图保留至多 300 个候选。

## 运行

在 S5000 项目根目录运行。使用共享 dataset/coco2017/val2017 和由官方标注过滤出的 [person 标注](../../../../dataset/coco2017_person.json)。

```bash
model='detection/ludongxiao/models/ryanjames-yolo12l-person-seg'
run="$model/result/coco2017_person_bbox_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## COCO2017 人体边框评测

北京时间 2026-11-17 11:09:49 完成。使用 COCO2017 val2017 的全部 5,000 张图，其中 2,693 张有 person 标注，合计 11,004 个官方标注框，保留 crowd 标记。AP 和 AP50 为 person 边框指标，使用项目统一 COCO bbox 协议。平均前向时间为预热 20 次后单张同步 GPU 前向的均值，包含分割头。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 64.519189% | 86.369656% | 27.624183 |

[完整运行](result/coco2017_person_bbox_20261117T030646_054443319Z/)包含[评分 JSON](result/coco2017_person_bbox_20261117T030646_054443319Z/standardized_detection/metrics.json)、预测文件及[逐图计时](result/coco2017_person_bbox_20261117T030646_054443319Z/forward_timings.csv)。
