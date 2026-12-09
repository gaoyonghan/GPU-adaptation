# dima806/deepfake_vs_real_image_detection

权重来源：https://huggingface.co/dima806/deepfake_vs_real_image_detection

固定 revision：`29e4cf9efc543845610045f6ba7e88e5cf9d9301`。

评测集为 TheKernel01/140k-Real-and-Fake-Faces 的 test，共 20,000 张。
数据版本为 `2abaf3c034ac29accfb36a6062a54a14823ee893`，使用 `dataset/140k-real-and-fake-faces/`。

使用 [wangxu_musa](../../environment/README.md)，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/dima806_deepfake_vs_real_image_detection'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/dima806_deepfake_vs_real_image_detection'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

固定 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP/TF32。
结果写入 result/run_001/，公共评分及摘要提供 Accuracy（Top-1）、Fake 类 Precision、Fake 类 Recall 和平均前向耗时。复测显式指定新运行目录。

## 已知限制

正式评测使用 Hugging Face 重打包版的完整 test 划分。其与 Kaggle 原始档案的逐图一致性和训练数据重叠情况尚未核验。Fake 类对应 StyleGAN 生成图像，结果反映该测试集上的表现。

<!-- wangxu-s5000-full-result -->
## S5000 正式评测

`weights/` 中使用 `config.json`、`model.safetensors`、`preprocessor_config.json`，校验值见 `weights/model_files.sha256`。

北京时间 2026-12-02 16:41:20 完成，设备为 MTT S5000（`musa:0`），共 20,000 张。
运行记录见 [`result/full_s5000_20261202_164027_052585172/`](result/full_s5000_20261202_164027_052585172/)。`summary.json` 记录实际配置与耗时，`standardized_classification/metrics.json` 由公共评分器生成。

| 指标 | 结果 |
|---|---:|
| Top-1 | 54.4450% |
| Fake 类 Precision | 54.4940% |
| Fake 类 Recall | 53.9000% |
| 平均前向耗时 | 2.0646 ms/张 |
