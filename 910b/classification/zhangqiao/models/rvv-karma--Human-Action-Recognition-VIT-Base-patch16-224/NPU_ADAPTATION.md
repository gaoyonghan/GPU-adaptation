# NPU 适配记录：rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224

## 1. 适配结论与运行环境

- 910B 正式推理与评测已完成，状态 completed。运行环境 /data/lijianxu/env/zhangqiao/classification/zhangqiao-classification-910b；CANN 8.5.0；Python 3.11.16；PyTorch 2.7.1+cpu；torch-npu 2.7.1.post2；torchvision 0.22.1+cpu；Transformers 4.47.0；timm 1.0.29。
- 实际设备 npu:0，每模型独占一张卡。

## 2. 实际修改的文件

| 文件路径 | 原始行为 | 910B 实际改法 |
| --- | --- | --- |
| inference.py、inference/predict.py、inference/run_pipeline.py | 原推理流程按 CUDA/GPU 设备执行。 | 改为 910B NPU 执行；下方保留原适配记录中的实际改动细节。 |

### 适配记录中的实际改动

- 将推理入口调整为 910B NPU 执行路径，设备选择限定为 npu:x，去除 CUDA/其他 GPU 执行分支。
- 保留模型权重、原始图像预处理、输出类别与后处理、数据集范围和 CPU 侧评测逻辑。
- 修改文件：inference.py、inference/predict.py、inference/run_pipeline.py。
- ImageNet 标准目录模型读取现有 hf_labels.csv，并校验标签清单哈希、synset 到类别 ID 映射及 50,000 张图片覆盖。没有生成新的标注文件。
- 使用统一评测入口 /data/lijianxu/classification/evaluate.py 计算指标。

## 3. 数据、权重与评测口径

- 数据集路径 /data/lijianxu/dataset/Human_Action_Recognition；正式评分样本数 2520。
- 权重和配置位于模型目录的 weights/。统一评测入口 /data/lijianxu/classification/evaluate.py。

### 原记录中的模型与数据说明

- 模型目录：/data/lijianxu/classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224
- 原环境：A100 CUDA 推理环境（本目录原始评测脚本）
- 目标环境：/data/lijianxu/env/zhangqiao/classification/zhangqiao-classification-910b
- 运行设备：昇腾 910B，单卡 npu:x，每卡一个模型
- 输入数据：见模型 inference.py/config.json 中的 dataset_name，实际验证通过

## 4. 验证结果

- 独立冒烟目录 result/run_smoke；正式结果目录 result/run_910b_001。
- 正式指标 top1_accuracy 92.5397%；top5_accuracy 99.7222%；accuracy 92.5397%；balanced_accuracy 92.5397%；weighted_f1 92.5165%。
- 平均同步前向耗时 2.087464 ms/样本。

### 原验证记录

- 独立 10 张冒烟推理和统一 evaluate.py 评分通过，结果保存在独立冒烟目录。
- 全量结果：/data/lijianxu/classification/zhangqiao/models/rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224/result/run_910b_001，状态 completed，推理覆盖 2520 张图。
- 指标：2520 张，Top-1 92.5397%，Top-5 99.7222%。
- 平均模型前向时间：2.087464 ms/张（同步 NPU 前向时间，不含预处理和评分）。
- 正式结果与冒烟结果位于独立目录，预测、指标和状态文件未混用。

## 5. 限制与待办

- 现有记录未列出尚未解决的 NPU 阻断或待办。
