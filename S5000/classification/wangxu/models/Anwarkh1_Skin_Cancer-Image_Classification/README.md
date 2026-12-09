# Anwarkh1/Skin_Cancer-Image_Classification

权重来自 [模型发布页](https://huggingface.co/Anwarkh1/Skin_Cancer-Image_Classification/tree/e37ebda4a662db26d9221c78f6c72b1cb8736ce0)，固定 revision 为 `e37ebda4a662db26d9221c78f6c72b1cb8736ce0`。 `weights/` 使用 `config.json`、`model.safetensors`、`preprocessor_config.json`，校验值见 `weights/model_files.sha256`。

使用 [ISIC 2018 Task 3](https://challenge.isic-archive.com/data/#2018) 的完整 `test` 划分，共 1,512 张、7 类。数据位于 `dataset/ISIC2018/`。

激活 [wangxu_musa](../../environment/README.md)，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/Anwarkh1_Skin_Cancer-Image_Classification'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/Anwarkh1_Skin_Cancer-Image_Classification'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 可指定 MUSA 卡号。默认选择可用显存最大的 S5000，复测用 `--output-dir` 指向新的运行目录。 `--smoke` 仅检查第一批 32 张，并在摘要标明范围。

固定 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批，关闭 AMP 和 TF32。同步计时覆盖单批前向，排除预热、输入传输和后处理。

默认输出 `result/run_001/`，包含摘要、日志、源码快照、样本清单以及预期的公共评分 bundle。报告 Top-1、Top-5 和平均前向耗时。

## 已知限制

- 七类官方测试标注与模型类别按名称映射。测试成绩仅对应这份皮肤镜图像分类基准。

<!-- wx10-s5000-reviewed -->
## S5000 正式评测

北京时间 2026-12-02 21:20:20 完成，使用 MTT S5000（`musa:5`）覆盖完整的 1,512 张。运行记录见 [`result/run_001/`](result/run_001/)。已核对权重、默认入口、环境映射、样本覆盖和公共评分。

| 指标 | 结果 |
|---|---:|
| Top-1 | 68.4524% |
| Top-5 | 99.2725% |
| 平均前向耗时 | 2.0634 ms/张 |
