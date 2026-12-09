# animetimm/convnextv2_huge.dbv4-full

## 权重与环境

使用 [官方检查点](https://huggingface.co/animetimm/convnextv2_huge.dbv4-full/tree/18177355d1448a69bafb0410a0608e144f714e8b)。模型权重经国内镜像从 `Makki2104/animetimm` 的固定版本获取，其内容 SHA-256 与官方发布值一致。预处理与标签配置来自固定的官方 revision。版本与校验值见 `weights/model_files.sha256`。

使用 [wangxu_musa 环境](../../environment/README.md)。评测使用官方 512×512 测试预处理，先按原宽高比用双线性插值缩放、居中补白，再按官方测试配置转张量并归一化。分类器输出 12,476 个 sigmoid 概率。

## 评测集与限制

使用 [Danbooru Recent 50K](https://huggingface.co/datasets/shuttleai/danbooru_recent_50k/tree/046d59d6b30fee30136ca28fc22649477533adf2) 的完整发布集，共 49,811 张。共享数据位于 `dataset/danbooru_recent_50k/`。按发布图片的 Danbooru post ID 关联固定版本的 Danbooru 人工维护通用标签，来源记录在 `label_provenance.json`。

评分覆盖模型的 9,225 个通用标签，保留角色及内容分级的原始分数。通用标签按名称精确匹配，未标注的词表内标签作为负例。Micro-F1 和 Macro-F1 使用发布者指标表的固定阈值 0.40。mAP 和 Macro-F1 对有正例的标签取平均。训练图像重叠未经独立核实，报告仅对应本评测集和通用标签范围。

## 运行与评分

从 S5000 仓库根目录激活共享环境后执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/animetimm_convnextv2_huge.dbv4-full'
run_dir="$PWD/$model_dir/result/run_001"
python -I -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/animetimm_convnextv2_huge.dbv4-full'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -I -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

默认使用可用显存最多的 S5000。用 `--device` 指定卡号，用 `--smoke` 验证第一批 32 张，用 `--output-dir` 指定模型 `result/` 下的新运行目录。

正式配置为 FP32、eager、batch 32、4 个 DataLoader workers、CPU 线程 1/1、预热 1 批，关闭 AMP 和 TF32。前向计时包含 MUSA 同步，排除预热、数据传输和后处理。

默认运行生成摘要、日志、样本清单、源码快照和公共多标签 bundle。评分产物为 `standardized_multilabel/metrics.json`，报告 mAP、Micro-F1、Macro-F1 和平均前向耗时。

<!-- dbv4-huge-s5000-reviewed -->
## S5000 正式结果

北京时间 2026-12-03 09:58:35，评测 49,811 张。运行摘要和验收见 [result/run_001/](result/run_001/)。

| 指标 | 结果 |
|---|---:|
| mAP | 79.6561% |
| Micro-F1 | 79.1763% |
| Macro-F1 | 74.7432% |
| 平均前向耗时 | 75.6603 ms/张 |
