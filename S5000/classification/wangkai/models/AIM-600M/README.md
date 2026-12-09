# Apple AIM-600M

模型 apple/AIM-600M 固定 revision 9831bd4c2e8072f2f8f0e89cc10564a33f74de9a，权重与配置保存在 weights/；下载器校验固定大小及 SHA-256。inference/aim 保存原生模型代码及许可证，来源 apple/ml-aim revision a018ae3208ef3289cae9aa024947e0bb3b71d3ff。

使用共享 dataset/imagenet-1k/val 验证集，50,000 张图片、1,000 类；标签来自同目录的 hf_labels.csv 和 imagenet1k_synsets.txt。统一入口使用原生 224×224 预处理、已发布分类头及 probe 层，完成推理和输出转换，并调用 classification/evaluate.py。

共用 classification/wk/environment/wk-musa-s5000.txt，激活方法见同目录 README。选一张空闲物理 GPU 后从项目根目录运行：

    python -I -u classification/wk/models/AIM-600M/inference.py

默认 FP32、batch 8、8 个数据加载进程；追加 --limit 9 做小批检查。每次运行在本模型 result/imagenet_val_*/ 或 result/smoke_*/ 写入 predictions.jsonl、summary.json、公共评测 standardized_classification/、run.log、status.json 和 run_record.json。模型卡指标不是本机实际评测结果。
