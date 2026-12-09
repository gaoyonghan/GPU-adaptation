# prithivMLmods/Watermark-Detection-SigLIP2

权重和预处理配置来自[发布检查点](https://huggingface.co/prithivMLmods/Watermark-Detection-SigLIP2/tree/ce32ed8fe48872dd7d15e1db2602a0d50ddceae0)。固定 revision 为 `ce32ed8fe48872dd7d15e1db2602a0d50ddceae0`，权重由国内镜像下载，校验值见 `weights/model_files.sha256`。

使用 [Watermark Benchmark v18](https://huggingface.co/datasets/langminer/watermark-benchmark-v18/tree/de7dba4a078f403b75ae8641991d831aa1440c1b) 的完整 `GLM-Verified Test` 划分，共 259 张、2 类。共享数据位于 `dataset/watermark-benchmark-v18/`，模型输入为 224×224。

按[环境说明](../../environment/README.md)激活 `wangxu_musa`，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/prithivMLmods_Watermark-Detection-SigLIP2'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/prithivMLmods_Watermark-Detection-SigLIP2'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 指定 MUSA 卡号。默认选择可用显存最大的 S5000。复测通过 `--output-dir` 指定新目录。`--smoke` 仅用前 32 张进行功能验证。

正式配置为 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。耗时为同步后的前向区间，排除预热、传输和后处理。

默认输出 `result/run_001/`，包含官方模型摘要、样本清单、源码快照、运行日志和分类 bundle。报告 Top-1、Precision、Recall 和平均前向耗时，正类为 `Watermark`。

## 已知限制

- 使用发布者的完整 GLM 核验划分，包含 125 张无水印和 134 张有水印。有水印包含发布商、签名、相机和图库类。评分以发布标签为准。

首次全量运行的 SigLIP 视觉注意力实际使用 SDPA，该次结果目录已清理。正式结果来自显式核验 eager 注意力的复跑。复跑请用 `--output-dir` 指定新目录。

<!-- wx14-s5000-reviewed -->
## S5000 正式评测

北京时间 2026-12-03 07:39:24 完成，使用 MTT S5000（`musa:5`）覆盖完整的 259 张。运行记录见 [`result/full_s5000_20261203_073903_615822104/`](result/full_s5000_20261203_073903_615822104/)。已核对权重、默认入口、环境映射、样本覆盖和公共评分。

| 指标 | 结果 |
|---|---:|
| Top-1 | 66.4093% |
| Precision | 64.5963% |
| Recall | 77.6119% |
| 平均前向耗时 | 2.1178 ms/张 |
