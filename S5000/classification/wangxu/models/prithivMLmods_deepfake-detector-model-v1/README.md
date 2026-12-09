# prithivMLmods/deepfake-detector-model-v1

权重和预处理配置来自[发布检查点](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1/tree/c5cb24c6a159dd2b57ca15c6a1065bd0ce8fa380)。固定 revision 为 `c5cb24c6a159dd2b57ca15c6a1065bd0ce8fa380`，权重由国内镜像下载，校验值见 `weights/model_files.sha256`。

使用 [140k Real and Fake Faces](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces/tree/2abaf3c034ac29accfb36a6062a54a14823ee893) 的完整 `test` 划分，共 20,000 张、2 类。共享数据位于 `dataset/140k-real-and-fake-faces/`，模型输入为 224×224。

按[环境说明](../../environment/README.md)激活 `wangxu_musa`，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/prithivMLmods_deepfake-detector-model-v1'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/prithivMLmods_deepfake-detector-model-v1'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 指定 MUSA 卡号。默认选择可用显存最大的 S5000。复测通过 `--output-dir` 指定新目录。`--smoke` 仅用前 32 张进行功能验证。

正式配置为 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。耗时为同步后的前向区间，排除预热、传输和后处理。

默认输出 `result/run_001/`，包含官方模型摘要、样本清单、源码快照、运行日志和分类 bundle。报告 Top-1、Precision、Recall 和平均前向耗时，正类为 `Fake`。

## 已知限制

- Fake 为 StyleGAN 生成的人脸。该成绩衡量合成人脸识别，评测范围为此基准的完整测试集。

首次全量运行的 SigLIP 视觉注意力实际使用 SDPA，该次结果目录已清理。正式结果来自显式核验 eager 注意力的复跑。复跑请用 `--output-dir` 指定新目录。

<!-- wx14-s5000-reviewed -->
## S5000 正式评测

北京时间 2026-12-03 07:39:49 完成，使用 MTT S5000（`musa:4`）覆盖完整的 20,000 张。运行记录见 [`result/full_s5000_20261203_073852_071116022/`](result/full_s5000_20261203_073852_071116022/)。已核对权重、默认入口、环境映射、样本覆盖和公共评分。

| 指标 | 结果 |
|---|---:|
| Top-1 | 81.2850% |
| Precision | 96.7010% |
| Recall | 64.7800% |
| 平均前向耗时 | 2.1573 ms/张 |
