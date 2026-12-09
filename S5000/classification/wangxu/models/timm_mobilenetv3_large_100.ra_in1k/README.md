# timm/mobilenetv3_large_100.ra_in1k

权重来自 [模型发布页](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k/tree/96f46a1c52932f27492dff66c72378eb99b443a7)，固定 revision 为 `96f46a1c52932f27492dff66c72378eb99b443a7`。 `weights/` 使用 `config.json`、`model.safetensors`，校验值见 `weights/model_files.sha256`。

使用 [ImageNet-1K](https://huggingface.co/datasets/ILSVRC/imagenet-1k) 的完整 `validation` 划分，共 50,000 张、1,000 类。数据位于 `dataset/imagenet-1k/`。

激活 [wangxu_musa](../../environment/README.md)，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/timm_mobilenetv3_large_100.ra_in1k'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/timm_mobilenetv3_large_100.ra_in1k'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 可指定 MUSA 卡号。默认选择可用显存最大的 S5000，复测用 `--output-dir` 指向新的运行目录。 `--smoke` 仅检查第一批 32 张，并在摘要标明范围。

固定 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批，关闭 AMP 和 TF32。同步计时覆盖单批前向，排除预热、输入传输和后处理。

默认输出 `result/run_001/`，包含摘要、日志、源码快照、样本清单以及预期的公共评分 bundle。报告 Top-1、Top-5 和平均前向耗时。

## 已知限制

使用检查点 `pretrained_cfg` 中的测试预处理。准确率适用于 ImageNet-1K 验证集的 1,000 类任务，耗时对应本次 S5000 的 FP32 和 batch 32 配置。训练数据与验证集的逐图重叠情况未经独立核验。
