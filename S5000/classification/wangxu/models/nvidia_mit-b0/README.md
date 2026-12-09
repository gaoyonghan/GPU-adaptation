# nvidia/mit-b0

权重来自 [模型发布页](https://huggingface.co/nvidia/mit-b0/tree/80983a413c30d36a39c20203974ae7807835e2b4)，固定 revision 为 `80983a413c30d36a39c20203974ae7807835e2b4`。 `weights/` 使用 `config.json`、`preprocessor_config.json`、`pytorch_model.bin`，校验值见 `weights/model_files.sha256`。

使用 [ImageNet-1K](https://huggingface.co/datasets/ILSVRC/imagenet-1k) 的完整 `validation` 划分，共 50,000 张、1,000 类。数据位于 `dataset/imagenet-1k/`。

激活 [wangxu_musa](../../environment/README.md)，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/nvidia_mit-b0'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/nvidia_mit-b0'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 可指定 MUSA 卡号。默认选择可用显存最大的 S5000，复测用 `--output-dir` 指向新的运行目录。 `--smoke` 仅检查第一批 32 张，并在摘要标明范围。

固定 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批，关闭 AMP 和 TF32。同步计时覆盖单批前向，排除预热、输入传输和后处理。

默认输出 `result/run_001/`，包含摘要、日志、源码快照、样本清单以及预期的公共评分 bundle。报告 Top-1、Top-5 和平均前向耗时。


## 输入尺寸

采用发布检查点附带的 512×512 预处理配置。

## 已知限制

使用检查点的图像分类头与 512×512 预处理。报告仅覆盖 ImageNet-1K 的 1,000 类图像分类任务；像素级语义分割需要独立的检查点和评测协议。
