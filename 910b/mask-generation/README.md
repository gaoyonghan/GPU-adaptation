# 掩码生成 · 昇腾 910B

本任务的 910B 使用范围为 13 个已适配模型，支持点、框、文本或视频初始掩码提示。

[模型索引](lirongfu/README.md) · [环境说明](lirongfu/environment/README.md) · [数据与指标](lirongfu/docs/datasets-910b.md)

## 使用顺序

1. 从模型索引选择模型，填写其 README 中的项目、数据和环境路径。
2. 加载 CANN、激活已有环境，执行 NPU 自检。
3. 运行小样本推理，导出评测包，并对同一轮结果评分。
4. 按模型协议运行全量，核对完成状态、数据范围和 mIoU。

各模型沿用自己的提示批次和执行策略，视频的一个样本是一段完整视频，MedSAM 的一个样本是病例，不能套用统一图片批量参数。

## 目录与结果

```text
mask-generation/
  README.md
  evaluate.py
  lirongfu/
    README.md
    environment/
    docs/datasets-910b.md
    mask_runtime/
    sources/
    maintained_sources/
    models/<模型名>/
      README.md
      inference.py
      inference/
      weights/best_model.pth
      result/
```

共享运行器、原生源码和模型配置是运行所需组件，不要只复制 inference.py。数据放在项目级 dataset/，可通过 MASK_DATASET_ROOT 覆盖。模型页使用独立 MASK_RESULT_ROOT 保存新结果，运行器在其下追加模型名，避免覆盖历史汇总。

公共 evaluate.py 只读取评测包计算 mIoU，不重新推理。请传入本轮具体的 runs/<编号> 包目录；包根目录的索引仅代表已发布的最近全量结果。评分会保存文件，独立评分不是只读操作。

## 验收

核对运行状态、模型身份、数据协议、样本范围及包内 metrics.json 的 miou。miou 为 0–1 的小数，按百分比登记时乘 100。精度按同一轮预测和 GT 计算；计时仅作为辅助记录。

当前模型索引不纳入 Xenova SlimSAM、ONNX SAM3 Tracker 和 Falcon-Perception；它们的目录和独立记录不在本轮调整范围，也不应纳入这 13 个模型的统一运行清单。
