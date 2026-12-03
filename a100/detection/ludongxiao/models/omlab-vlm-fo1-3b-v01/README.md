# omlab/VLM-FO1-3B-v01

历史 A100 记录覆盖 5,000 张图，使用 `cuda:0`，推理和 bbox AP 评测均完成。

## 准备环境和输入

按照[环境说明](../../environment/README.md)创建并激活 `omlab-vlm-fo1-3b-v01`。在仓库的 `a100/` 目录执行，`A100_ARTIFACTS` 指向有权限读取的制品根目录。

使用共享 `coco2017/val2017/` 和 `coco2017/annotations/instances_val2017.json`。 使用作者的 UPN 候选框，权重分片合计约 8.9 GB，历史运行用 BF16 和 40 GB A100。

```bash
model=detection/ludongxiao/models/omlab-vlm-fo1-3b-v01
artifacts="$A100_ARTIFACTS/$model"
export A100_DATASET_ROOT="${A100_DATASET_ROOT:-$PWD/dataset}"
mkdir -p "$model/weights" "$A100_DATASET_ROOT"
cp -R -- "$artifacts/weights/." "$model/weights/"
mkdir -p "$model/inference/inputs" "$model/inference/vendor"
cp -- "$artifacts/inference/inputs/cocoVal2017_with_upn_score_0.3_0.8.jsonl" "$model/inference/inputs/"
cp -R -- "$artifacts/inference/vendor/." "$model/inference/vendor/"
```

## 推理和评测

```bash
export CUDA_VISIBLE_DEVICES=0
python "$model/inference.py" --limit 3 --warmup 1 --output-dir "$model/result/smoke_001"
python "$model/inference.py" --output-dir "$model/result/run_001"
python detection/evaluate.py --run-dir "$PWD/$model/result/run_001"
```

全量推理生成 `inference_output.json`、`run.json`、预测和计时文件。标准 COCO 评分输入随结果生成，评测后在运行目录生成 `evaluation_summary.json`。重复运行时用新的结果目录。

`--output-dir` 必须位于本模型的 `result/` 目录。模型目录中可直接运行 `python inference.py`，默认共享数据路径以文件位置解析，默认输出为带时间戳的运行目录。

历史归档位于 `$artifacts/result/a100_coco2017_val_20261128T032221_340657697Z_2564/`。其中的全量结果对应历史执行版本，本目录的 GitHub 入口仍待在 A100 上从新环境复测。
