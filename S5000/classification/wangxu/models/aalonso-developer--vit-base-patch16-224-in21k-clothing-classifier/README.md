# aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier

## 权重

A100 来源为 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier/weights/`。
同步保留归档内的 4 个文件及其原始相对路径。逐文件 SHA-256 记录位于
`weights/a100_weights.sha256`，仅在本项目权重全部通过校验后生成。

## 数据集

共享 `dataset/` 下对应路径为 DeepFashion-Category-and-Attribute-Prediction-Benchmark。A100 评测范围为 官方 test 的 14 类子集，32,692 张。
原始入口和评测约定见 `shenligong/model inference for GPU adaptation/classification/gaoyonghan/models/aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier/README.md`。

<!-- wx-isolated-model-start -->
## S5000 运行环境与配置

`aalonso-developer/vit-base-patch16-224-in21k-clothing-classifier` 使用独立环境 `wangxu_musa_yolo_h5_overlay`。该环境读取 `wangxu_musa` 的 Python
和 MUSA 版 PyTorch，并把新依赖安装到自己的 venv 目录。创建与激活命令见
[共享环境说明](../../environment/README.md)，新增依赖见 `wangxu_musa_yolo_h5_overlay.txt`。

A100 实测 FP32、batch 64、4 个 workers、预热 3 批。S5000 沿用慢版图像处理器和上述配置。

## 运行与评分

激活独立环境后，从平台仓库根目录执行。

```bash
model='classification/wangxu/models/aalonso-developer--vit-base-patch16-224-in21k-clothing-classifier'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S)"
python -B "$model/inference.py" --device 4 --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认全量入口首次使用 `result/run_001/`。目录已存在时自动创建新的 `full_s5000_*` 目录。公共评分的 `--run-dir` 应指向本次推理的输出目录。

使用 `--output-dir` 为正式复测指定新目录，使用 `--smoke` 检查少量数据。
正式运行保留预测与标注、公共评分、源代码快照、环境、运行日志和 MUSA 同步前向计时。

## 权重、数据与已知限制

服装项目用 h5py 3.16.0 读取原始 `tf_model.h5`，逐张量按 A100 的映射严格载入 PyTorch ViT。加载阶段无需 TensorFlow。每次运行核对原权重摘要，并按官方标注重建 DeepFashion test 中匹配的 14 类、32,692 张图，与 A100 清单逐条核对。归档只保存原生 Top-3 排名，公共 Top-5 字段为空，模型摘要另记 Top-3。 首轮实际读取 DeepFashion，但摘要沿用了通用模板的数据集目录。正式对比使用已更正元数据的复跑。

## S5000 正式结果 full_s5000_1796436999634073776

| 权重版本 | 样本数 | Top-1 | Top-5 | 平均前向 ms/张 |
| --- | ---: | ---: | ---: | ---: |
| 原始 H5 | 32,692 | 63.1072% | — | 1.9649 |

原生 Top-3 为 85.6479%。

结果在 [result/full_s5000_1796436999634073776/](result/full_s5000_1796436999634073776/)。
