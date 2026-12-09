# Nahrawy/AIorNot on CIFAKE

原生 Swin-Tiny 二分类，固定 revision 569e9f0798e4b20f10c3ec408e32c2316b9fa0bb。权重及配置在 weights/，下载器核验大小及完整 SHA-256。使用发布的 ViT 图像处理配置：RGB 224×224、bicubic、ImageNet mean/std。原配置沿用旧的 ViTFeatureExtractor 标记，代码显式使用对应 ViTImageProcessor 加载同一份配置，不改变预处理参数。

共享输入 dataset/CIFAKE/test-00000-of-00001.parquet，共 20,000 条，源 FAKE=0、REAL=1 各 10,000 条。模型 real=0、ai=1，必须反转真值：模型目标=1-源label。图片和真值均来自 Parquet 原始数据，源文件 SHA-256 在入口校验；小批量交错覆盖两类。原图 32×32，结果仅反映此数据集，不代表对所有生成方式的性能。训练数据重叠未核实。

共用 classification/wk/environment/wk-musa-s5000.txt。激活并选择一张空闲物理卡后，从项目根目录运行：

    python -I -u classification/wk/models/AIorNot/inference.py

默认 FP32、batch 32、0 数据加载进程。--limit 33 可检查小批量。统一入口完成权重检查、数据预处理、原生推理、输出转换并调用公共 classification/evaluate.py。所有结果在本模型 result/cifake_test_*/ 或 result/smoke_*/，包括 predictions.jsonl、summary.json、standardized_classification/metrics.json、run.log、status.json 和 run_record.json。二分类 Top-5 不适用。
