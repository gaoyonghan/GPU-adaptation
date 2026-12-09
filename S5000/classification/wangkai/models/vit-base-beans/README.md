# vit-base-beans

模型 nateraw/vit-base-beans，ViT 三分类，权重固定 revision 41f85ace09a4613c2c65495b3b8465c4ceee1d00，入口检查 SHA-256 并在缺失时下载。使用模型原生 RGB 224×224 预处理。

默认共享数据集 dataset/beans 的 test 分片共 128 张，类别为 angular_leaf_spot、bean_rust、healthy。标签清单行号对应 Parquet 原始行，加载图片时校验 SHA-256，模型和标签 ID 一致。模型在同源数据集上训练，测试集结果仅反映该测试分片。

使用 classification/wk/environment/ 下的 wk-musa-s5000.txt 共用环境。设置 MUSA_VISIBLE_DEVICES 为一张空闲物理 GPU 并按环境 README 激活后，从项目根目录运行：

    python -I -u classification/wk/models/vit-base-beans/inference.py

默认 FP32、batch size 32、数据加载进程 0。追加 --limit 33 可检查小批量。入口完成权重校验、预处理、推理、格式转换并调用 classification/evaluate.py。
所有输出位于本模型 result/beans_test_*/ 或 result/smoke_*/：summary.json 包含准确率和计时，standardized_classification/metrics.json 为公共评测指标，predictions.jsonl 包含逐图 Top-3 类别，run.log、status.json、run_record.json 为日志和状态。类别少于五类，Top-5 不适用；报告 Top-1、宏平均指标。
