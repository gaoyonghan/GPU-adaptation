# NPU 适配记录：timm_vit_base_patch16_224.augreg2_in21k_ft_in1k

## 1. 适配结论与运行环境

- 910B 正式推理与评测已完成，状态 completed。运行环境 /data/lijianxu/env/zhouyuyan/classification/zhouyuyan-910b；CANN 8.5.0；Python 3.11.16；PyTorch 2.7.1+cpu；torch-npu 2.7.1.post2；torchvision 0.22.1+cpu；Transformers 4.47.0；timm 1.0.27。
- 实际设备 npu:3，每模型独占一张卡。

## 2. 实际修改的文件

| 文件路径 | 原始行为 | 910B 实际改法 |
| --- | --- | --- |
| inference.py、inference/run_pipeline.py、inference/predict.py、inference/device_runtime.py | 原推理流程按 CUDA/GPU 设备执行。 | 改为 910B NPU 执行；下方保留原适配记录中的实际改动细节。 |

### 适配记录中的实际改动

- inference.py 与 inference/run_pipeline.py 使用单卡 npu:x 入口，结果交给 /data/lijianxu/classification/evaluate.py。
- inference/predict.py 将模型前向与输入张量放在 NPU，同步后统计前向耗时，保留原评测协议。
- inference/device_runtime.py 初始化、检查并报告 NPU 运行时。
- 原冒烟和全量评测通过内存加载经 SHA-256 校验的 timm 1.0.27 wheel。

## 3. 数据、权重与评测口径

- 数据集路径 /data/lijianxu/dataset/ImageNet2012；正式评分样本数 50000。
- 权重和配置位于模型目录的 weights/。统一评测入口 /data/lijianxu/classification/evaluate.py。

## 4. 验证结果

- 独立冒烟目录 result/run_smoke；正式结果目录 result/run_910b_001。
- 正式指标 top1_accuracy 85.1080%；top5_accuracy 97.5360%；accuracy 85.1080%；balanced_accuracy 85.1080%；weighted_f1 84.9231%。

### 原验证记录

- 2026 年 12 月 8 日，从周雨燕 venv 直接导入 timm 1.0.27，复测 8 条样本，冒烟推理和统一评测通过。按样本与历史冒烟对齐，Top-1 类别和完整 Top-k 排序一致。

- 冒烟 result/run_smoke 处理 8 张，全量 result/run_910b_001 处理 50,000 张。
- Top-1 为 910B 85.1080%、A100 85.1020%，差值 +0.0060 个百分点。
- Top-5 为 910B 97.5360%、A100 97.5260%，差值 +0.0100 个百分点。
- 固定样本核对（冒烟与 A100 全量中的相同样本）按 sample_id 和标签对齐 8/8 张，Top-1 类别一致 8/8，完整 Top-k 排序一致 6/8。对齐同一类别的分数共 40 项，最大绝对误差 0.0110998，平均 0.000929732。
- 全量预测核对按 sample_id 和标签对齐 50000/50000 张，Top-1 类别一致 49943/50000，完整 Top-k 排序一致 46845/50000。对齐同一类别的分数共 248617 项，最大绝对误差 0.0309429，平均 0.000470423。
- 摊销前向耗时为 910B 0.8818 ms/张（batch 8）、A100 2.1061 ms/张（batch 32），差值 -1.2243 ms/张。两边使用不同 batch，耗时反映各自实测配置。

## 5. 限制与待办

- 现有记录未列出尚未解决的 NPU 阻断或待办。
