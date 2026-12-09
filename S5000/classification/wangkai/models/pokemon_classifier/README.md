# Pokémon 分类器

模型 imjeffhi/pokemon_classifier，ViT 898 类。权重固定 revision a0320ae82f402f7caba6e988efd1d5e6d10f99cf，入口按大小和 SHA-256 校验。采用模型原生 RGB 224×224 预处理。

默认共享数据集 dataset/pokemon-classification-gen1-9，使用 test_model_compatible.csv 对应 test.parquet 的 2321 张、898 类。超出模型类别的 209 张已排除，图鉴编号减 1 映射模型索引。数据与模型训练图片重叠情况未知。

使用 classification/wk/environment/ 的 wk-musa-s5000.txt 共用环境，创建和激活方法见该目录 README。设置 MUSA_VISIBLE_DEVICES 为一张空闲物理 GPU，设置 MUSA_HOME 和 LD_LIBRARY_PATH，再从项目根目录运行：

    python -I -u classification/wk/models/pokemon_classifier/inference.py

默认 FP32、batch 32、数据加载进程 0。追加 --limit 33 检查小批量。入口完成权重校验、预处理、推理、标准格式转换并调用 classification/evaluate.py。结果位于本模型 result/pokemon_test_*/ 或 result/smoke_*/：summary.json 为准确率和计时；standardized_classification/metrics.json 为公共评测；predictions.jsonl 为逐图预测；run.log、status.json、run_record.json 为日志和状态。
