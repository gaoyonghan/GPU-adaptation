# omlab/VLM-FO1-3B-v01

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/omlab-vlm-fo1-3b-v01/weights/`。

```bash
bash detection/run-s5000.sh 'omlab-vlm-fo1-3b-v01' "$GPU" smoke
```

模型接收图像、候选框和文本提示，生成物体类别及其候选框索引。权重来自[固定提交](https://huggingface.co/omlab/VLM-FO1-3B-v01/tree/15788f0d303509abacba5f97b52c9ff625080319)。在 weights/ 下执行 sha256sum -c model_files.sha256 可检查权重和配置。

使用[作者发布的 COCO 评测输入](https://github.com/om-ai-lab/VLM-FO1/blob/348c1e8163a8fca5ed621cdfab0c94e3432336bd/evaluation/processed_data/cocoVal2017_with_upn_score_0.3_0.8.jsonl)。候选框和置信分数由作者预先用 UPN 生成，随模型推理代码保存。评分输入使用共享 COCO2017 val2017 的 5,000 张图和官方标注，输出沿用 UPN 的候选框分数，并按原作者解析逻辑由 VLM-FO1 输出类别。

S5000 使用 MUSA BF16 来运行视觉编码和文本生成，注意力采用 PyTorch SDPA。TorchVision RoIAlign 使用 CPU FP32 实现，结果交回模型继续推理。环境见[依赖清单](../../environment/vlm-fo1-musa.txt)。

### 运行

从项目根目录执行。可加 --limit 4 做小样本验证。

```bash
model='detection/ludongxiao/models/omlab-vlm-fo1-3b-v01'
run="$model/result/coco2017_val_$(date -u +%Y%m%dT%H%M%S_%NZ)"
MUSA_VISIBLE_DEVICES=1 python3 "$model/inference.py" --warmup 2 --output-dir "$run" &&
    ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 detection/evaluate.py --run-dir "$run"
```

也可用 --shard-index 和 --shard-count 分片运行。每份结果存入同一运行目录下以 shard_ 开头的独立子目录。然后执行模型入口的 --merge-shards 选项生成完整评分包。

前向计时从输入准备完成后的 model.generate 调用开始，覆盖视觉编码、CPU RoIAlign 和自回归生成。UPN 候选框为预生成数据。逐图原始模型文本保存在分片或单次推理的 generated_answers.jsonl，评分结果保存在完整运行的 standardized_detection/metrics.json。

## COCO2017 全量评测

北京时间 2026-11-17 09:24:25 完成。使用作者预生成的 UPN 候选框及 5,000 张 COCO2017 验证图片。该次运行用 7 张 S5000 各自推理分片，每张卡预热 2 次，合并后通过统一评测入口评分。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 44.335636% | 58.532262% | 1835.104376 |

查看[完整结果](result/coco2017_val_20261117T010059_603799607Z/merged/)或[各分片的生成记录](result/coco2017_val_20261117T010059_603799607Z/)。共有 0 个索引对应 COCO 类别表之外的生成类别，0 个索引超出候选列表，0 张图生成到达 4,096 token 上限。
