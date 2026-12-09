# Swin-Base IN22K on ImageNet-1K

模型 microsoft/swin-base-patch4-window7-224-in22k，固定 revision 68dc76680a5bf3bdf670669f3025dc9be2e30781。weights/ 保存原始 21,841 类权重与预处理配置，逐文件核验 SHA-256，不替换或训练分类头。
使用官方 Microsoft/Swin-Transformer 的 data/map22kto1k.txt，固定 SHA-256 4fff66d6f337db6dd0b41d1b6c863e617f9400d37892df630eecfcfa50131aab。原始映射文件在 inference/。源地址 https://raw.githubusercontent.com/microsoft/Swin-Transformer/main/data/map22kto1k.txt

源数据集为 dataset/imagenet-1k/val 的 50,000 张验证图，实际评测按下述规则使用 49,950 张、999 类。模型先产生原始 21,841 类 logits，再按官方映射选取 1,000 类，排除下述冲突类别后按 999 类 logits 计算 Top-1、Top-5。输出概率是在已核验的 999 类子集上重新 softmax 的条件概率。该结果是 ImageNet-1K 子集映射评测，不是原始 21,841 类评测；不能与原生 1K 微调版不加区分地比较。
预测 JSONL 同时保留 native_22k_top5、投影 Top-5 和对应源类别 ID，映射与评测口径记录于 summary 和 protocol。原生 224×224 预处理由权重配置加载。

共用 classification/wk/environment/wk-musa-s5000.txt。按环境 README 激活并选择一张空闲 GPU，从项目根目录运行：

    python -I -u classification/wk/models/swin-base-patch4-window7-224-in22k/inference.py

默认 FP32、batch 32、0 数据加载进程。--limit 33 可检查小批量。入口统一启动权重校验、推理、映射和公共 classification/evaluate.py 评分；结果仅在本模型 result/imagenet_val_*/ 或 result/smoke_*/。包括预测、summary、standardized_classification/metrics.json、run.log、status.json、run_record.json。


## 映射核对后的实际范围

逐类比较发现：官方 map 的 ImageNet-1K 类别 850（teddy bear）对应 22K 索引 5564，其配置名称为 chemise/shimmy/shift/slip/teddy（服饰），语义不符。默认排除该项及其 50 张图片，保留另外 999 类、49,950 张，并对评分类别重新编号；原始文件保持不变。mapping_validation.json 保存全部差异，原始 22K Top-5 仍完整保留。此范围覆盖原验证集除该类别之外的全部图片。
