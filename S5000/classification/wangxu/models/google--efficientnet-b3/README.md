# google--efficientnet-b3

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/google--efficientnet-b3/weights/`。
同步保留归档内的 5 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 imagenet-1k/val。A100 评测范围为 ImageNet-1K 验证集。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/google--efficientnet-b3/README.md`。

<!-- wx-remaining18 -->
## S5000 运行与评分

使用共享环境 `wangxu_musa.yml`，参阅[环境说明](../../environment/README.md)。
在仓库根目录运行以下命令，结果包含逐图预测、公共评分、源码快照和同步前向计时。

```bash
conda activate wangxu_musa
model='classification/wangxu/models/google--efficientnet-b3'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。 `--device` 指定 S5000 设备号，`--smoke` 只用于功能核验。

## 数据与评测口径

- ImageNet-1K 完整验证集，50,000 张。使用经设备证据确认的 NVIDIA A100 PyTorch FP32 运行。
- FP32，batch 8，workers 0，预热 0 批。
- 权重、配置与校验摘要保存于 `weights/`。归档证据为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/google--efficientnet-b3/result/full_20261121_092030_2cb937/m088/pytorch_fp32/standardized_classification/annotations.json`。

## S5000 评测结果

[full_s5000_1796445922538394989](result/full_s5000_1796445922538394989/) 共 50,000 张。Top-1 80.4360%，Top-5 95.3480%，平均同步前向 2.4255 ms/张。

A100 同口径公共评分 Top-1 80.4380%，S5000 差值 -0.0020 个百分点。对比记录见 [full_s5000_1796445922538394989/comparison.json](result/full_s5000_1796445922538394989/comparison.json)。
