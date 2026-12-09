# microsoft/resnet-152

模型固定 revision 189229b1590873cc46c03813abc7d0a7cb8f02b2，模型和配置保存在 weights/，统一入口校验已固定的大小及 SHA-256。使用原生图像处理器和 224×224 输入。

默认读取 dataset/imagenet-1k/val 中 ImageNet-1K 验证集 50,000 张、1,000 类；真值来自相邻 hf_labels.csv 和 imagenet1k_synsets.txt。统一入口完成权重检查、预处理、推理、转换，并调用分类公共 classification/evaluate.py。

共用 classification/wk/environment/wk-musa-s5000.txt，按该目录 README 激活并选择一张空闲物理卡，从项目根目录运行：

    python -I -u classification/wk/models/resnet-152/inference.py

默认 FP32、batch size 32、8 个 CPU 数据加载进程。追加 --limit 33 可检查小批量。结果仅写入本模型 result/imagenet_val_*/ 或 result/smoke_*/；predictions.jsonl 为逐图预测，summary.json 含准确率与计时，standardized_classification/metrics.json 为公共评测，run.log、status.json、run_record.json 保存日志和状态。
