# armvectores/yolov8n_handwritten_text_detection

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/armvectores-yolov8n-handwritten-text-detection/weights/`。

```bash
bash detection/run-s5000.sh 'armvectores-yolov8n-handwritten-text-detection' "$GPU" smoke
```

ArmVectores 发布的亚美尼亚语手写词框检测模型，类别为 word。权重来自[固定提交](https://huggingface.co/armvectores/yolov8n_handwritten_text_detection/tree/e144d41b93d51e4b4eac005c5e4a5a38bd92b44d)。
在 weights/ 内执行 sha256sum -c model_files.sha256 可核验权重。部署使用[Ultralytics 8.2.2 环境](../../environment/ultralytics-8.2.2.txt)和 S5000 MUSA FP32，输入为 640 × 640 等比例填充。CPU NMS 使用置信度阈值 0.001、IoU 阈值 0.7，每图输出最多 300 个候选。

## 运行

在 S5000 项目根目录执行。模型入口默认先走共享 COCO2017 验证集。

```bash
model='detection/ludongxiao/models/armvectores-yolov8n-handwritten-text-detection'
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py"
run="$model/result/armvectores_test_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --dataset dataset/armvectores-handwritten-text-detection-test --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

## 官方验证集评测

北京时间 2026-11-17 10:07:42 完成。先对 COCO2017 的全部 5,000 张验证图执行推理。统一评测确认 COCO2017 的标注没有词框类别。本表使用[作者指定的验证集](../../../../dataset/armvectores-handwritten-text-detection-test/README.md)，共 18 张图及 2,184 个词框。
AP 和 AP50 使用项目 COCO bbox 协议，每张图最多计入 100 个预测框。18 张图中，11 张的标注词框数超过 100。
平均时间为 S5000 逐张同步 GPU 前向的均值，预热 20 次，单位为毫秒/张。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 43.773669% | 65.210388% | 6.493543 |

[官方验证集运行目录](result/armvectores_test_20261117T020731_683943833Z/)内包含[评分 JSON](result/armvectores_test_20261117T020731_683943833Z/standardized_detection/metrics.json)和逐图计时。[COCO2017 推理目录](result/coco2017_val_20261117T020448_689513192Z/)保存预测、逐图计时和评测日志。
