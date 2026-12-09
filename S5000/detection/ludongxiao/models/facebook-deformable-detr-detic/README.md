# facebook/deformable-detr-detic 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/facebook-deformable-detr-detic/weights/`。

```bash
bash detection/run-s5000.sh 'facebook-deformable-detr-detic' "$GPU" smoke
```

使用官方 `model.safetensors` 运行 LVIS v1 `val` 全集。评测覆盖 19,809 张原图、1,203 个类别及 244,707 个 bbox 标注。 [上游模型](https://huggingface.co/facebook/deformable-detr-detic) · [共享数据说明](../../../../dataset/lvis_v1/README.md)

| 评分口径 | AP（IoU 0.50–0.95） | AP50 | APr |
|---|---:|---:|---:|
| 官方 LVIS bbox | 32.405529% | 45.789503% | 26.407676% |
| 项目统一 COCO bbox | 12.116865% | 16.686283% | — |

每张图各产生 300 个预测框，合计 5,942,700 个。同步前向平均 **77.740589 ms/张**，三张卡的逐图同步前向时间合计 1,539.963334 秒。已核对全量图像覆盖、框格式、类别映射、标注与权重校验值。见 `delivery_audit.json`。

## 权重、运行与评分

- 权重来自 Hugging Face 修订 `d51d3f354ab6b4f9cd5b2e7297377472163d57c1`，SHA-256 为 `a1a5695ef80c4f68a6221d85d5e7d0b1da93f460a8c7594ebd9337ec60f0d11d`。模型配置为双阶段 Deformable DETR、ResNet-50 主干和 300 个查询。模型的 1,203 个标签名称按顺序逐项对应到官方 LVIS 类别 ID。 [固定版本权重](https://huggingface.co/facebook/deformable-detr-detic/blob/d51d3f354ab6b4f9cd5b2e7297377472163d57c1/model.safetensors)
- 使用发布的图像处理器，按短边 800、长边上限 1,333 等比例缩放，并采用发布的 RGB 归一化。前向采用 Transformers 4.51.3 的 eager attention 与 PyTorch `grid_sample`，在 MUSA 上以 FP32 执行。
- CPU 对分类 logits 取 sigmoid，在查询与类别的联合维度选择分数最高的 300 个候选，再恢复到原图并保留正面积框。官方 Detic 配置的每图检测上限为 300。 [Detic 推理配置](https://github.com/facebookresearch/Detic/blob/main/configs/Base-DeformDETR_L_R50_4x.yaml)
- 三张卡分别负责连续的图像分片，每卡 batch=1、关闭 TF32、首图预热 20 次。平均前向耗时是全部图片同步前向时间之和除以图片数，范围包含模型前向，排除读图、预处理、传输、坐标解码、写盘和评分。
- 官方 `lvis==0.5.3` 评分使用验证集的已验证负类别和非穷尽类别字段，报告 AP、AP50、APr。项目统一 `detection/evaluate.py` 同时生成原有的 COCO bbox 评分结果。两种评分使用同一批原图像素 `xywh` 预测。 [官方 LVIS API](https://github.com/lvis-dataset/lvis-api)

6 张 LVIS 验证图的 CPU/MUSA 输出逐类配对了 1,800 个框，最低匹配 IoU 为 `0.991989`。`xywh` 绝对误差的第 99 百分位为 `0.012208` 像素，最大为 `0.485901` 像素。置信度最大差异为 `0.001246`。详见 `result/runtime_validation.json`。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/facebook-deformable-detr-detic'
run="$model/result/lvis_v1_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
base="$HOME/workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10"

MUSA_VISIBLE_DEVICES=4,6,7 python3 "$model/inference.py" --devices musa:0 musa:1 musa:2 --output-dir "$run" &&
  "$base" detection/evaluate.py --run-dir "$run" &&
  PYTHONPATH="$PWD/detection/ludongxiao/environment/.runtime/lvis-0.5.3:$PWD/detection/ludongxiao/environment/.runtime/transformers-4.51.3-cpuvision" \
    "$base" "$model/score_lvis.py" --run-dir "$run"
```

单卡运行时可用 `MUSA_VISIBLE_DEVICES=4` 和默认设备参数。`--limit 6` 用于小样本验证。本次全量执行时数据仍在补齐，启用了 `--wait-for-images 1200`，等待图片的时间排除在前向计时之外。推理复用共享环境，原生评分另使用已安装的 `lvis==0.5.3`。 [推理依赖清单](../../environment/transformers-4.51.3-cpuvision.txt)

本次结果位于 `result/lvis_v1_val_20261203T142954_769551176Z/`。其中 `summary.txt` 汇总结果，`predictions.json` 和 `forward_timings.csv` 分别保存逐图预测及计时，`run.json` 和 `model_info.json` 记录运行配置。官方 LVIS 结果保存在 `lvis_metrics.json`，项目统一评分可见 `standardized_detection/metrics.json` 和 `evaluation_summary.json`。
