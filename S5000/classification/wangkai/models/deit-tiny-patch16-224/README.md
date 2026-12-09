# DeiT-Tiny patch16 224

模型 facebook/deit-tiny-patch16-224，固定 revision b3428f18dcc7b543470d07f14b4a4157815d1880，发布配置的架构为 ViTForImageClassification。权重和配置直接保存在 weights/，入口先核对完整大小与 SHA-256，缺失时下载。分类头严格核对，没有缺失或不匹配参数。

默认使用共享 dataset/imagenet-1k/val 中完整的 ImageNet-1K 验证集 50,000 张、1,000 类。独立真值来自相邻 hf_labels.csv 和 imagenet1k_synsets.txt，已核对模型类别顺序。使用仓库固定 preprocessor_config.json 经 AutoImageProcessor 加载：RGB、224×224、mean/std 为各通道 0.5。模型卡文字中的 256 缩放/中心裁剪及 ImageNet 均值与此文件不同；本项目遵循下载的处理器配置，并在 summary 中记录实际配置，指标不能直接视为论文复现成绩。

共用 classification/wk/environment/wk-musa-s5000.txt。激活并选择一张空闲物理 GPU 后，从项目根目录执行：

    python -I -u classification/wk/models/deit-tiny-patch16-224/inference.py

默认 FP32、batch 32、0 数据加载进程；--limit 33 用于小批验证。统一入口完成权重检查、原生预处理、推理、标准输出转换和公共 classification/evaluate.py 评分。所有输出位于本模型 result/imagenet_val_*/ 或 result/smoke_*/：predictions.jsonl、summary.json、standardized_classification/metrics.json、run.log、status.json、run_record.json。
