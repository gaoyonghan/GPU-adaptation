# CynthiaCR--emotions_classifier

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/CynthiaCR--emotions_classifier/weights/`。
同步保留归档内的 10 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 Visual_Emotional_Analysis/Dataset。A100 评测范围为 fixed_stratified_160_of_800。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/CynthiaCR--emotions_classifier/README.md`。

<!-- wx-remaining18 -->
## S5000 运行与评分

使用共享环境 `wangxu_musa.yml`，参阅[环境说明](../../environment/README.md)。
在仓库根目录运行以下命令，结果包含逐图预测、公共评分、源码快照和同步前向计时。

```bash
conda activate wangxu_musa
model='classification/wangxu/models/CynthiaCR--emotions_classifier'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。 `--device` 指定 S5000 设备号，`--smoke` 只用于功能核验。

## 数据与评测口径

- Visual Emotional Analysis 固定评测划分，160 张。沿用归档的固定 8 类 160 张、原 Keras 等效预处理和已校验的转换权重。A100 缺完整 GPU 基线。
- FP32，batch 16，workers 0，预热 3 批。
- 权重、配置与校验摘要保存于 `weights/`。归档证据为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/CynthiaCR--emotions_classifier/result/run_002/split_manifest.json`。

## S5000 评测结果

[run_001](result/run_001/) 共 160 张。Top-1 40.6250%，Top-5 100.0000%，平均同步前向 2.0953 ms/张。
