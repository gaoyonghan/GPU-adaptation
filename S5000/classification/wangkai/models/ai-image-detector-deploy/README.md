# AI image detector

模型 haywoodsloan/ai-image-detector-deploy，SwinV2 二分类，固定权重 revision 4ae1822603cb1ec980c217cfde1ef1b8e0477a16；权重文件放在 weights/，入口检查大小及 SHA-256，缺失时可从镜像下载。使用仓库预处理配置，把 RGB 图片缩放到 256×256。

默认读取共享数据集 dataset/CIFAKE/test-00000-of-00001.parquet，共 20,000 张图片，假图和真图各 10,000 张。源标签 FAKE=0 对应模型 artificial=0，REAL=1 对应 real=1。图像与标注来自 Parquet，入口核验文件 SHA-256、类别及分布，并按类别交错顺序推理；小批量检查覆盖两类。原图 32×32，结果适用于此数据集，模型训练数据重合情况未知。

使用 classification/wk/environment/ 中的 wk-musa-s5000.txt 共用环境，按该目录 README 创建和激活，设置 MUSA_VISIBLE_DEVICES 为单张空闲卡，再从项目根目录运行：

    python -I -u classification/wk/models/ai-image-detector-deploy/inference.py

默认 FP32、batch size 32、数据加载进程 0；可追加 --limit 32 检查小批量。入口完成权重检查、原生预处理、推理、标准格式转换并调用 classification/evaluate.py。结果位于本模型 result/cifake_test_*/ 或 result/smoke_*/；predictions.jsonl 为逐图 Top-2，summary.json 为准确率与计时，standardized_classification/metrics.json 为公共评测，run.log、status.json 和 run_record.json 为日志与状态。由于只有两类，Top-5 不适用。
