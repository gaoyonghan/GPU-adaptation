# Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large/weights/`。
同步保留归档内的 7 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 FER2013; fer2013/deadskull7。A100 评测范围为 PrivateTest。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large/README.md`。

<!-- wx-remaining18 -->
## S5000 运行与评分

使用共享环境 `wangxu_musa.yml`，参阅[环境说明](../../environment/README.md)。
在仓库根目录运行以下命令，结果包含逐图预测、公共评分、源码快照和同步前向计时。

```bash
conda activate wangxu_musa
model='classification/wangxu/models/Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。 `--device` 指定 S5000 设备号，`--smoke` 只用于功能核验。

## 数据与评测口径

- FER2013 PrivateTest，3,589 张。临时评分。模型配置仅提供 LABEL_0 到 LABEL_6，使用 A100 归档候选映射并逐样本保留原始 logits。
- FP32，batch 8，workers 0，预热 1 批。
- 权重、配置与校验摘要保存于 `weights/`。归档证据为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/Tanneru--Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large/result/full_repair_20261121_092030_2cb937/m081/full/run_20261121_145210_002941/standardized_classification/annotations.json`。

## S5000 临时评分

[run_001](result/run_001/) 共 3,589 张。Top-1 65.6450%，Top-5 —，平均同步前向 8.1537 ms/张。
