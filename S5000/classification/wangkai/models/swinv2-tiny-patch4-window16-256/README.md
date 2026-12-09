# SwinV2-Tiny patch4 window16 256

模型 microsoft/swinv2-tiny-patch4-window16-256，固定 revision f4d3075206f2ad5eda586c30d6b4d0500f312421。权重及配置位于 weights/，下载器逐文件校验完整大小及 SHA-256。采用原生 Swinv2ForImageClassification，全部参数严格匹配，使用发布的处理器：RGB 256×256、bicubic、ImageNet 均值和标准差，实际处理配置记录在 summary。

共享输入 dataset/imagenet-1k/val，完整 50,000 张验证图片、1,000 类；独立真值为相邻 hf_labels.csv 和 imagenet1k_synsets.txt，模型类别顺序已核对。
共用 classification/wk/environment/wk-musa-s5000.txt，创建及激活方法见同目录 README。选择一张空闲 GPU 后，从项目根目录运行：

    python -I -u classification/wk/models/swinv2-tiny-patch4-window16-256/inference.py

默认 FP32、batch 32、0 数据加载进程。--limit 33 可做小批量检查。统一入口完成权重检查、预处理、原生推理、标准格式转换及公共 classification/evaluate.py 评分。所有结果仅写入本模型 result/imagenet_val_*/ 或 result/smoke_*/，包括 predictions.jsonl、summary.json、standardized_classification/metrics.json、run.log、status.json 和 run_record.json。
