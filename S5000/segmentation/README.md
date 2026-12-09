# 图像分割

S5000 当前批次位于 `segmentation/wangxu/models/<model-name>/`，项目目录名与 A100 基线一致。贡献者共用 `segmentation/wangxu/environment/`。每个模型的 `weights/` 保存权重和配置，`result/<run-id>/` 保存正式运行证据。

共享数据位于平台根目录的 `dataset/<dataset-name>/`。各数据集保留来自 A100 的独立资产和样本清单，用于固定划分、样本 ID、顺序、图像和原始标注。

在 S5000 上复跑前，先读取 A100 对应模型项目的 README，并以其正式评测使用的权重、数据和实验配置作为基线。完成模型接入后补充模型推理命令，以及任务级公共评分的输入、输出和使用说明。

<!-- wangxu-s5000-segmentation-start -->
## 王旭的 S5000 图像分割评测

每个模型的 inference.py 生成 result/<run-id>/coco_bundle/。manifest.json 记录样本覆盖和评测协议，COCO JSON 记录真实标注、预测实例和语义区域。

~~~bash
python -B segmentation/evaluate.py --run-dir segmentation/wangxu/models/<model-name>/result/<run-id>
~~~

公共评分生成 results.json。依据模型任务和标注，计算 mIoU 或前景 IoU、类别区域 Mask AP，以及适用时的原生实例 COCO Mask AP。
<!-- wangxu-s5000-segmentation-end -->
