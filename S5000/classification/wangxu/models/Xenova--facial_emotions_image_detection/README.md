# Xenova--facial_emotions_image_detection

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Xenova--facial_emotions_image_detection/weights/`。
同步保留归档内的 17 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 datasets_171_200/facial_emotions/raw/facial-emotion-expressions.zip。A100 评测范围为 validation, one archive tree only (exclude duplicate images/images tree)。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Xenova--facial_emotions_image_detection/README.md`。

<!-- wx-remaining18 -->
## S5000 运行与评分

使用共享环境 `wangxu_musa.yml`，参阅[环境说明](../../environment/README.md)。
在仓库根目录运行以下命令，结果包含逐图预测、公共评分、源码快照和同步前向计时。

```bash
conda activate wangxu_musa
model='classification/wangxu/models/Xenova--facial_emotions_image_detection'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。 `--device` 指定 S5000 设备号，`--smoke` 只用于功能核验。

## 数据与评测口径

- validation, one archive tree only (exclude duplicate images/images tree)，7,066 张。复用 A100 修复批次，排除验证集重复目录。
- FP32，batch 1，workers 0，预热 10 批。
- 权重、配置与校验摘要保存于 `weights/`。归档证据为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Xenova--facial_emotions_image_detection/result/full_repair_20261121_092030_2cb937/m173/pytorch_fp32/standardized_classification/annotations.json`。

## S5000 评测结果

[run_001](result/run_001/) 共 7,066 张。Top-1 87.8290%，Top-5 99.8585%，平均同步前向 10.8632 ms/张。

A100 同口径公共评分 Top-1 87.8290%，S5000 差值 +0.0000 个百分点。对比记录见 [run_001/comparison.json](result/run_001/comparison.json)。

<!-- wx-remaining18-timing -->
## 前向计时对比

A100 归档前向 9.5130 ms/张。归档的后端精度开关缺完整证据，速度仅记录各次运行值。
