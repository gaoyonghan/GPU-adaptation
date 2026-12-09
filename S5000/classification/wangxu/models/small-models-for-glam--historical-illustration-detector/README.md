# small-models-for-glam--historical-illustration-detector

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/small-models-for-glam--historical-illustration-detector/weights/`。
同步保留归档内的 14 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 imagein_holdout_unpublished/data。A100 评测范围为 A100 归档的评测输入。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/small-models-for-glam--historical-illustration-detector/README.md`。

<!-- wx-remaining18 -->
## S5000 运行与评分

使用共享环境 `wangxu_musa.yml`，参阅[环境说明](../../environment/README.md)。
在仓库根目录运行以下命令，结果包含逐图预测、公共评分、源码快照和同步前向计时。

```bash
conda activate wangxu_musa
model='classification/wangxu/models/small-models-for-glam--historical-illustration-detector'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。 `--device` 指定 S5000 设备号，`--smoke` 只用于功能核验。

## 数据与评测口径

- ImageIN/ImageIn_annotations 固定范围，1,896 张。归档 1,896 张与作者原测试集的对应关系未核实。
- FP32，batch 1，workers 0，预热 0 批。
- 权重、配置与校验摘要保存于 `weights/`。归档证据为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/small-models-for-glam--historical-illustration-detector/result/full_20261121_092030_2cb937/m083/pytorch_fp32/standardized_classification/annotations.json`。

## S5000 评测结果

[full_s5000_1796445629923685244](result/full_s5000_1796445629923685244/) 共 1,896 张。Top-1 97.3629%，Top-5 —，平均同步前向 7.1190 ms/张。

A100 同口径公共评分 Top-1 97.4156%，S5000 差值 -0.0527 个百分点。对比记录见 [full_s5000_1796445629923685244/comparison.json](result/full_s5000_1796445629923685244/comparison.json)。
