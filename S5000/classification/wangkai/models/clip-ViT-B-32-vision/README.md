# Qdrant/clip-ViT-B-32-vision — S5000 单卡零样本分类

统一入口为 `inference.py`，使用项目共享 `dataset/imagenet-1k/val` 的 50,000 张有标注验证图片，计算 Top-1 / Top-5。路径均按脚本位置推导，不复制共享数据，不修改中央 `classification/evaluate.py`。

## 模型与运行方式

- 原始视觉权重：Qdrant/clip-ViT-B-32-vision，revision `e0c24ed0fa57fa3e4f97f30de74c51d944036ace`，保留 `weights/model.onnx`，SHA256 `c68d3d9a200ddd2a8c8a5510b576d4c94d1ae383bf8b36dd8c084f94e1fb4d63`。
- 该仓库输出归一化的 512 维视觉特征，没有训练好的 ImageNet 分类头。
- 所安装的 ONNX Runtime 1.20.1 只有 CPU/Azure provider，不能用它声称在 S5000 GPU 上运行。因此本实验从原始 ONNX initializer 精确映射全部权重，严格加载到同结构 Transformers CLIPVisionModelWithProjection，使用 PyTorch MUSA eager 注意力。没有改用另一套视觉模型参数。
- 映射结果 `weights/vision_from_onnx.safetensors` 在 CPU 与原始 ONNX 对比随机批次及 3 张真实图片；最大绝对误差约 1.13e-6。原始 ONNX 和转换后权重均保留。
- 配套文本权重来自 Qdrant 模型卡链接的 sentence-transformers/clip-ViT-B-32，revision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`，保存在 `weights/text_encoder/`。其全部视觉参数与 Qdrant ONNX 完全相等，作为配套关系核验；该 checkpoint 的视觉参数不用于替换实验模型。

## 固定评测协议

使用 timm ImageNetInfo 的 1000 类标准顺序，与共享 imagenet1k_synsets.txt 严格比对。类别名取 label_descriptions() 的第一个英文名称，以固定模板 `a photo of a {class_name}.` 编码；无验证集提示词调参或训练。文本特征只在 CPU 预生成一次，保存为 `weights/imagenet_text_features.safetensors`。图像和文本均做 L2 归一化，分类 logits = 100 × cosine similarity；保留全部 1000 类排序。

预处理使用 Qdrant 原始 CLIPImageProcessor：RGB、短边 bicubic resize 224、中心裁剪224×224、1/255 rescale、CLIP mean/std。所有具体提示词、类别、预处理和来源记录在 weights/zeroshot_protocol.json。单模板结果不能直接等同于官方多模板 ensemble 成绩，也不能写成有监督 ImageNet 分类头的精度。

## 环境与准备

共享 MUSA 环境 `/home/ecs-user/.venvs/wk-musa-s5000`，依赖映射在 wk/environment/model_environment.csv，完整清单为 wk-clip-vision.txt（共享基础环境与 clip-vision-extra.txt）。ONNX CPU 准备工具已隔离安装到本模型 inference/runtime，不替换共享包。

如需重新下载原始权重：`python inference/download_weights.py`。上游参数固定 revision，按上游 LFS SHA256 或 Git blob 校验。只核验可用 `python inference/download_weights.py --verify-only`。

若衍生文件缺失，`inference.py` 会启动 CPU prepare_artifacts.py 生成并做 ONNX 对比；正常启动则校验 artifact_manifest.json 的全部文件大小和 SHA256。无需用户逐个运行辅助脚本。只做 CPU 准备核验可用 `MUSA_VISIBLE_DEVICES= python inference/check_cpu.py`；该输出明确标记为准备检查，不属于 S5000 精度/性能实验。

## 单卡执行

GPU 5 是准备时观察到的空闲卡，执行前可自行换成其他空闲物理卡；逻辑设备始终 musa:0。冒烟失败会终止，不继续全量。默认 FP32、batch32、4 workers。

```bash
(
set -e
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/clip-ViT-B-32-vision"
python inference.py --device musa:0 --precision float32 --batch-size 32 --num-workers 4 --limit 32
python inference.py --device musa:0 --precision float32 --batch-size 32 --num-workers 4
)
```

## 输出与计时

每次在 result/ 创建独立 smoke_* 或 imagenet_val_* 子目录，包含 predictions.jsonl、summary.json、run.log、status.json、run_record.json、dataset_manifest.json、standardized_classification/metrics.json 和 evaluation_summary.json。统一入口将预测转换为公共格式并调用中央 classification/evaluate.py，同时核对原生 Top-1/Top-5 计数与公共评分结果一致。

mean_forward_ms_per_image 使用 MUSA 同步计时，包括图像编码、归一化和与缓存文本特征的相似度分类；排除 warmup、CPU 预处理、数据搬运和一次性 CPU 文本编码。images_per_second 则包含数据加载、warmup 和预测写入。两者不能混用。CPU 准备检查在 preparation_cpu_*，不得写入 S5000 实验统计表。

准备阶段仅做 CPU 核验，没有执行单卡 GPU 实验；S5000 实际兼容性、精度和性能以用户启动的 GPU 冒烟及全量结果为准。
