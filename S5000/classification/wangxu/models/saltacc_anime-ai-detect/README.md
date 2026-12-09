# saltacc/anime-ai-detect

权重和预处理配置来自[发布检查点](https://huggingface.co/saltacc/anime-ai-detect/tree/a636359b75e4bb7640b679a264eb43d0ff62bc0d)。固定 revision 为 `a636359b75e4bb7640b679a264eb43d0ff62bc0d`，权重由国内镜像下载，校验值见 `weights/model_files.sha256`。

使用 [AniPrO](https://huggingface.co/datasets/YAN-LIU05/AniPro/tree/6741e22575b54f951881161506c48cb3665135d5) 的完整 `real + text2image paired track` 划分，共 10,000 张、2 类。共享数据位于 `dataset/AniPro/`，模型输入为 224×224。

按[环境说明](../../environment/README.md)激活 `wangxu_musa`，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/saltacc_anime-ai-detect'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/saltacc_anime-ai-detect'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 指定 MUSA 卡号。默认选择可用显存最大的 S5000。复测通过 `--output-dir` 指定新目录。`--smoke` 仅用前 32 张进行功能验证。

正式配置为 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批、关闭 AMP 和 TF32。耗时为同步后的前向区间，排除预热、传输和后处理。

默认输出 `result/run_001/`，包含官方模型摘要、样本清单、源码快照、运行日志和分类 bundle。报告 Top-1、Precision、Recall 和平均前向耗时，正类为 `ai`。

## 已知限制

- 该口径覆盖发布的全部 5,000 张人工原图及配对的全部 5,000 张文生图。二分类仅评测整图生成来源，局部重绘分组单独发布。本数据按 CC BY-NC 4.0 用于研究评测。

<!-- wx14-s5000-reviewed -->
## S5000 正式评测

北京时间 2026-12-03 07:42:07 完成，使用 MTT S5000（`musa:7`）覆盖完整的 10,000 张。运行记录见 [`result/run_001/`](result/run_001/)。已核对权重、默认入口、环境映射、样本覆盖和公共评分。

| 指标 | 结果 |
|---|---:|
| Top-1 | 74.7700% |
| Precision | 95.4829% |
| Recall | 52.0000% |
| 平均前向耗时 | 2.2022 ms/张 |
