# WD SwinV2 Tagger v3

模型 p1atdev/wd-swinv2-tagger-v3-hf，固定 revision b09fdef86a3f9d4bf974ccaa5c87dcf846d3a2fd；权重和配置保存在 weights/，专属原生预处理源码在 inference/。入口检查固定文件哈希，使用原生处理器的白色补边及 448×448 处理，模型 FP32。

共享数据集 dataset/danbooru2022/data/data-0001.zip，固定 Danbooru2022 分片 5,000 张，图像与逐图逗号分隔标签一一对应，读取前验证 ZIP SHA-256。不解压和复制共享图片。模型词表含 10,861 标签；源名称小写、下划线转空格，模型 character: 前缀用于匹配角色标签。映射及未匹配标签记录到 tag_mapping_report.json。

原数据不提供 rating 真值，rating 标签从评分范围排除，不人为生成。词表外标签不计入；其他未标注的可评分标签按负类处理，标注可能不完整。mAP 和 Macro-F1 对当前分片中至少有一个正例的标签平均，Micro-F1 对所有可评分标签计算；默认 sigmoid 阈值 >=0.35。训练重叠未知，该固定分片不代表独立作者测试集。不同标签集与阈值的结果不可直接对比。

共用 wk 环境，见 classification/wk/environment/README.md 和 wk-musa-s5000.txt。选择一张空闲物理 GPU 后从项目根目录运行：

    python -I -u classification/wk/models/wd-swinv2-tagger-v3-hf/inference.py

默认 FP32、batch size 8、0 数据加载进程；追加 --limit 9 为小批验证。统一入口准备、推理、转换，然后调用公共 classification/evaluate.py 多标签协议。独立结果目录位于 result/danbooru_*/；summary.json 记录指标和计时，tag_mapping_report.json 记录映射，standardized_multilabel/ 包含独立标注、完整类别概率 scores.npy、protocol.json 和 metrics.json；run.log、status.json、run_record.json 保存日志和状态。Top-1/Top-5 单标签指标不适用。
