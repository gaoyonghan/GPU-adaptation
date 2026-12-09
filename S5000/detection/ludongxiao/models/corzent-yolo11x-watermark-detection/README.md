# corzent/yolo11x_watermark_detection — S5000

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/corzent-yolo11x-watermark-detection/weights/`。

```bash
bash detection/run-s5000.sh 'corzent-yolo11x-watermark-detection' "$GPU" smoke
```

当前默认数据集：`LLinked/sora-watermark-dataset`，原始完整 `val`，21张图、21个水印框。
固定数据版本：`04207040385c4d2ad49757158a775582ab387da1`。数据来源：https://huggingface.co/datasets/LLinked/sora-watermark-dataset
原始图片保持不变；YOLO class0 映射 category1 watermark，归一化中心框转换为原图COCO xywh，不筛图、不裁剪框。源文件逐项SHA256见数据目录source_manifest.json。

| AP | AP50 | 平均纯前向(ms/张) |
|---:|---:|---:|
| 35.340817% | 78.896747% | 61.700643 |

原始best.pt不变，SHA256 `6ac71b6ab8db27ec7928b5176e60a359c65e1579a5c1d58cf2f98df30cf3085e`；Ultralytics8.3.179，输入1280x1280，FP32，batch1，TF32关闭，首图20次预热排除。原生CPU FP32 Conv+BN融合、CPU NMS(conf0.001/IoU0.7/maxdet100)保持原配置。
本次只更换数据集输入、标注和默认入口。纯前向逐图GPU同步，排除读图、预处理、传输、CPU NMS、评分和保存。
采用未修改的共享detection/evaluate.py，COCO bbox IoU0.50:0.05:0.95、101 recall点、maxDets100。AP和AP50为本21张验证图的实测。

从项目根目录重跑：
```bash
MUSA_VISIBLE_DEVICES=4 python3 detection/ludongxiao/models/corzent-yolo11x-watermark-detection/inference.py
```
入口最后输出新结果目录，再使用配置好NumPy和pycocotools的MUSA Python执行 `detection/evaluate.py --run-dir <新结果目录>`。
指定其他已准备的数据集可用 `--dataset <dataset_root>`；其dataset_manifest.json需声明images_dir、annotations、id/name/split。标准COCO2017目录仍可显式传入。

本次结果：`result/sora_watermark_val_conf0001_20261126T115628_768571Z/`。原PITA与COCO结果保留在result/history/及原结果目录，改动前源码备份：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/corzent-yolo11x-watermark-detection/sources/history/before_sora_20261126T114242_554660Z`。

本次按confidence=0.001、NMS IoU=0.7再次完整推理。预测文件SHA256及全部评分指标与上一轮一致；逐图前向重新计时，详见repeat_audit.json。

## 用户RAR的test重跑

用户压缩包包含19张test图，与默认21张val不同。本次confidence0.001/NMS IoU0.7，AP=41.155136%，AP50=75.702548%，平均前向=61.684213ms/张。结果见 `result/sora_user_rar_test_conf0001_20261126T120245_464493Z/README.md`。
重新使用该包：在入口传入 `--dataset 'dataset/sora-watermark-dataset-user-rar'`，默认入口仍保留原val划分。
