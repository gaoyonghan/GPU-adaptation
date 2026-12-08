# NPU 适配记录：IrshadG_Clothes_Classification_hnm_1

## 1. 适配结论与运行环境

- 910B 正式推理与评测已完成，状态 completed。运行环境 /data/lijianxu/env/zhouyuyan/classification/zhouyuyan-910b；CANN 8.5.0；Python 3.11.16；PyTorch 2.7.1+cpu；torch-npu 2.7.1.post2；torchvision 0.22.1+cpu；Transformers 4.47.0；timm 1.0.27。
- 实际设备 npu:2，每模型独占一张卡。

## 2. 实际修改的文件

| 文件路径 | 原始行为 | 910B 实际改法 |
| --- | --- | --- |
| inference.py、inference/run_pipeline.py、inference/predict.py、inference/device_runtime.py | 原推理流程按 CUDA/GPU 设备执行。 | 改为 910B NPU 执行；下方保留原适配记录中的实际改动细节。 |

### 适配记录中的实际改动

- inference.py 与 inference/run_pipeline.py 使用单卡 npu:x 入口，结果交给 /data/lijianxu/classification/evaluate.py。
- inference/predict.py 将模型前向与输入张量放在 NPU，同步后统计前向耗时，保留原评测协议。
- inference/device_runtime.py 初始化、检查并报告 NPU 运行时。

## 3. 数据、权重与评测口径

- 数据集路径 /data/lijianxu/dataset/Myntra_external_hnm_matched；正式评分样本数 22497。
- 权重和配置位于模型目录的 weights/。统一评测入口 /data/lijianxu/classification/evaluate.py。

## 4. 验证结果

- 独立冒烟目录 result/run_smoke；正式结果目录 result/run_910b_001。
- 正式指标 top1_accuracy 65.2487%；top5_accuracy 94.1548%；accuracy 65.2487%；balanced_accuracy 68.8872%；weighted_f1 73.7597%。

### 原验证记录

- 冒烟 result/run_smoke 处理 8 张，全量 result/run_910b_001 处理 22,497 张。
- Top-1 为 910B 65.2487%、A100 65.2443%，差值 +0.0044 个百分点。
- Top-5 为 910B 94.1548%、A100 94.1681%，差值 -0.0133 个百分点。
- 固定样本核对（冒烟与 A100 全量中的相同样本）按 sample_id 和标签对齐 8/8 张，Top-1 类别一致 8/8，完整 Top-k 排序一致 8/8。对齐同一类别的分数共 40 项，最大绝对误差 0.00392735，平均 0.000459781。
- 全量预测核对按 sample_id 和标签对齐 22497/22497 张，Top-1 类别一致 22474/22497，完整 Top-k 排序一致 21967/22497。对齐同一类别的分数共 112260 项，最大绝对误差 0.0350536，平均 0.000328337。
- 摊销前向耗时为 910B 1.0204 ms/张（batch 8）、A100 2.3243 ms/张（batch 32），差值 -1.3039 ms/张。两边使用不同 batch，耗时反映各自实测配置。

## 5. 限制与待办

- 现有记录未列出尚未解决的 NPU 阻断或待办。
