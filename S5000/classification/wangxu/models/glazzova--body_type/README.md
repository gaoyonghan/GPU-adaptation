# glazzova--body_type

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/glazzova--body_type/weights/`。
同步保留归档内的 11 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 model174_proxy_3class_v1。A100 评测范围为 A100 诊断子集，36 张。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/glazzova--body_type/README.md`。

<!-- wx-remaining18 -->
## S5000 运行与评分

使用共享环境 `wangxu_musa.yml`，参阅[环境说明](../../environment/README.md)。
在仓库根目录运行以下命令，结果包含逐图预测、公共评分、源码快照和同步前向计时。

```bash
conda activate wangxu_musa
model='classification/wangxu/models/glazzova--body_type'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。 `--device` 指定 S5000 设备号，`--smoke` 只用于功能核验。

## 数据与评测口径

- 36 张带标签体型诊断集，36 张。保留原生四类输出。诊断集真值覆盖三类，预测 hulk 计错。历史 CPU 分数没有纳入 A100 对比。
- FP32，batch 4，workers 0，预热 1 批。
- 权重、配置与校验摘要保存于 `weights/`。归档证据为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/glazzova--body_type/result/full_20261121_092030_2cb937/m174/full/standardized_classification/annotations.json`。

## S5000 诊断集评分

[run_001](result/run_001/) 共 36 张。Top-1 36.1111%，Top-5 —，平均同步前向 1.8987 ms/张。
