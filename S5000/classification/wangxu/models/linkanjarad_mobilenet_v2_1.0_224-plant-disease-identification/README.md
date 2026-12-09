# linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification

权重来源：https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification

固定 revision：`c1861579a670fb6232258805b801cd4137cb7176`。

评测集为 mohanty/PlantVillage 的 color/test，共 10,709 张。
数据版本为 `9e97599868962bd0079b8db4b7f1efa9185fa1e7`，使用 `dataset/PlantVillage/`。

使用 [wangxu_musa](../../environment/README.md)，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/linkanjarad_mobilenet_v2_1.0_224-plant-disease-identification'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/linkanjarad_mobilenet_v2_1.0_224-plant-disease-identification'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

固定 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP/TF32。
结果写入 result/run_001/，公共评分及摘要提供 Top-1、Top-5 和平均前向耗时。复测显式指定新运行目录。

## 已知限制

模型使用过 Kaggle 版 PlantVillage，评测样本与训练数据的重叠情况尚未核验。

<!-- wangxu-s5000-full-result -->
## S5000 正式评测

`weights/` 中使用 `config.json`、`preprocessor_config.json`、`pytorch_model.bin`，校验值见 `weights/model_files.sha256`。

北京时间 2026-12-02 16:40:25 完成，设备为 MTT S5000（`musa:0`），共 10,709 张。
运行记录见 [`result/full_s5000_20261202_164008_598622007/`](result/full_s5000_20261202_164008_598622007/)。`summary.json` 记录实际配置与耗时，`standardized_classification/metrics.json` 由公共评分器生成。

| 指标 | 结果 |
|---|---:|
| Top-1 | 95.6298% |
| Top-5 | 99.9253% |
| 平均前向耗时 | 0.3410 ms/张 |
