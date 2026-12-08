# NPU 适配记录：aaraki_vit-base-patch16-224-in21k-finetuned-cifar10

## 1. 适配结论与运行环境

- 910B 正式推理与评测已完成，状态 completed。运行环境 /data/lijianxu/env/zhouyuyan/classification/zhouyuyan-910b；CANN 8.5.0；Python 3.11.16；PyTorch 2.7.1+cpu；torch-npu 2.7.1.post2；torchvision 0.22.1+cpu；Transformers 4.47.0；timm 1.0.27。
- 实际设备 npu:0，每模型独占一张卡。

## 2. 实际修改的文件

| 文件路径 | 原始行为 | 910B 实际改法 |
| --- | --- | --- |
| inference.py、inference/run_pipeline.py、inference/predict.py、inference/device_runtime.py | 原推理流程按 CUDA/GPU 设备执行。 | 改为 910B NPU 执行；下方保留原适配记录中的实际改动细节。 |

### 适配记录中的实际改动

- inference.py 与 inference/run_pipeline.py 使用单卡 npu:x 入口，结果交给 /data/lijianxu/classification/evaluate.py。
- inference/predict.py 将模型前向与输入张量放在 NPU，同步后统计前向耗时，保留原评测协议。
- inference/device_runtime.py 初始化、检查并报告 NPU 运行时。

## 3. 数据、权重与评测口径

- 数据集路径 /data/lijianxu/dataset/CIFAR10_test；正式评分样本数 10000。
- 权重和配置位于模型目录的 weights/。统一评测入口 /data/lijianxu/classification/evaluate.py。

## 4. 验证结果

- 独立冒烟目录 result/run_smoke；正式结果目录 result/run_910b_001。
- 正式指标 top1_accuracy 97.9100%；top5_accuracy 100.0000%；accuracy 97.9100%；balanced_accuracy 97.9100%；weighted_f1 97.9090%。

### 原验证记录

- 冒烟 result/run_smoke 处理 8 张，全量 result/run_910b_001 处理 10,000 张。
- Top-1 为 910B 97.9100%、A100 97.8800%，差值 +0.0300 个百分点。
- Top-5 为 910B 100.0000%、A100 100.0000%，差值 +0.0000 个百分点。
- 固定样本核对（冒烟与 A100 全量中的相同样本）按 sample_id 和标签对齐 8/8 张，Top-1 类别一致 8/8，完整 Top-k 排序一致 8/8。对齐同一类别的分数共 40 项，最大绝对误差 0.00303072，平均 0.000218134。
- 全量预测核对按 sample_id 和标签对齐 10000/10000 张，Top-1 类别一致 9997/10000，完整 Top-k 排序一致 9693/10000。对齐同一类别的分数共 49903 项，最大绝对误差 0.0135229，平均 0.000114278。
- 摊销前向耗时为 910B 1.0544 ms/张（batch 8）、A100 2.3439 ms/张（batch 32），差值 -1.2895 ms/张。两边使用不同 batch，耗时反映各自实测配置。

## 5. 限制与待办

- 现有记录未列出尚未解决的 NPU 阻断或待办。
