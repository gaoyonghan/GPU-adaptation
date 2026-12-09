# gatecitypreservation--architectural_styles

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/gatecitypreservation--architectural_styles/weights/`。
同步保留归档内的 18 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 datasets_171_200/architectural_styles/raw/architectural-styles-dataset.zip。A100 评测范围为 three previously selected candidate styles, one archive tree。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/gatecitypreservation--architectural_styles/README.md`。

<!-- wx-remaining18 -->
## S5000 运行与评分

使用共享环境 `wangxu_musa.yml`，参阅[环境说明](../../environment/README.md)。
在仓库根目录运行以下命令，结果包含逐图预测、公共评分、源码快照和同步前向计时。

```bash
conda activate wangxu_musa
model='classification/wangxu/models/gatecitypreservation--architectural_styles'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```


## 数据与评测口径

- three previously selected candidate styles, one archive tree，1,175 张。建筑风格替代集，限定公共评分纳入的 1,175 张。
- FP32，batch 1，workers 0，预热 10 批。
- 权重、配置与校验摘要保存于 `weights/`。归档证据为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/gatecitypreservation--architectural_styles/result/full_20261121_092030_2cb937/m189/full/m189/standardized_classification/annotations.json`。

## S5000 评测结果

## S5000 正式复测结果

- 2026-12-05，完整推理和计时 1,539 张，公共评分 1,175 张。
- FP32，batch 1，workers 0，预热 10 批。按 A100 归档设置关闭矩阵 TF32，开启卷积 TF32。
- Top-1 76.1702%，Top-5 不适用。平均同步前向 11.0600 ms/张，MUSA event 前向 10.9962 ms/张。
- 结果目录 [`result/full_s5000_1796466458883701579/`](result/full_s5000_1796466458883701579/)。A100 归档 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/gatecitypreservation--architectural_styles/result/full_20261121_092030_2cb937/m189/full/m189/standardized_classification/annotations.json`。
