# prithivMLmods--MetaCLIP-2-Age-Range-Estimator

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/prithivMLmods--MetaCLIP-2-Age-Range-Estimator/weights/`。
同步保留归档内的 5 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 datasets_171_200/age_classification/raw/0000.parquet; datasets_171_200/age_classification/raw/0001.parquet。A100 评测范围为 published train; no independent test。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/prithivMLmods--MetaCLIP-2-Age-Range-Estimator/README.md`。

## 运行命令

使用共享的 `wangxu_musa`。从仓库根目录执行。

```bash
model='classification/wangxu/models/prithivMLmods--MetaCLIP-2-Age-Range-Estimator'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

## 预期输出

正式结果保存到 `result/<run-id>/`，由分类公共评估入口读取标准输出。

## 已知限制

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。

<!-- wx-classification-reproduction -->
## A100 复现配置

- A100 正式运行记录 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/prithivMLmods--MetaCLIP-2-Age-Range-Estimator/result/full_20261121_092030_2cb937/m183/full/m183/status.json`
- published train; no independent test 共 19,016 张，沿用 A100 的样本顺序和标签
- FP32，batch 1，workers 0，预热 10 批
- S5000 使用 MUSA 同步前向计时，同时记录 MUSA event 计时用于核对 A100 的 CUDA event 口径
- A100 与 S5000 的 PyTorch 和设备运行时版本分别记录在结果摘要中。A100 的 CPU 线程数未见独立运行记录

## S5000 正式复测结果

- 2026-12-05，完整推理和公共评分 19,016 张。
- FP32，batch 1，workers 0，预热 10 批。按 A100 归档设置关闭矩阵 TF32，开启卷积 TF32。
- Top-1 95.6458%，Top-5 100.0000%。平均同步前向 6.5873 ms/张，MUSA event 前向 6.5226 ms/张。
- 结果目录 [`result/full_s5000_1796485311660941390/`](result/full_s5000_1796485311660941390/)。A100 归档 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/prithivMLmods--MetaCLIP-2-Age-Range-Estimator/result/full_20261121_092030_2cb937/m183/full/m183/status.json`。
