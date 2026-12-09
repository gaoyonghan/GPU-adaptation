# rizvandwiki/gender-classification-2

权重来自 [模型发布页](https://huggingface.co/rizvandwiki/gender-classification-2/tree/a999f3503a6893e3dc75350dd623f4219c71e3b9)，固定 revision 为 `a999f3503a6893e3dc75350dd623f4219c71e3b9`。 `weights/` 使用 `config.json`、`model.safetensors`、`preprocessor_config.json`，校验值见 `weights/model_files.sha256`。

使用 [FairFace](https://github.com/joojs/fairface) 的完整 `validation` 划分，共 10,954 张、2 类。数据位于 `dataset/FairFace/`。

激活 [wangxu_musa](../../environment/README.md)，从仓库根目录执行。

**首次运行**时，确认 `result/run_001/` 尚未创建，再执行下面的命令。

```bash
model_dir='classification/wangxu/models/rizvandwiki_gender-classification-2'
run_dir="$PWD/$model_dir/result/run_001"
python -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**正式复跑**时，执行下面的命令。它以北京时间生成新结果目录，并在推理成功后对同一目录评分。

```bash
model_dir='classification/wangxu/models/rizvandwiki_gender-classification-2'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

`--device` 可指定 MUSA 卡号。默认选择可用显存最大的 S5000，复测用 `--output-dir` 指向新的运行目录。 `--smoke` 仅检查第一批 32 张，并在摘要标明范围。

固定 FP32、eager、batch 32、4 workers、CPU 线程 1/1、预热 1 批，关闭 AMP 和 TF32。同步计时覆盖单批前向，排除预热、输入传输和后处理。

默认输出 `result/run_001/`，包含摘要、日志、源码快照、样本清单以及预期的公共评分 bundle。报告 Accuracy（Top-1）、Precision、Recall 和平均前向耗时。二分类报告以 male 为正类。

## 已知限制

- 指标衡量与 FairFace 的 Female/Male 标注一致性，未核实训练样本重叠。
