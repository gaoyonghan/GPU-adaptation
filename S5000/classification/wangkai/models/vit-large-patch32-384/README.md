# google/vit-large-patch32-384

权重来源 https://huggingface.co/google/vit-large-patch32-384 ，固定提交 a2b30ad36d02e99f045cd2ecfc71e0ae16991efa。weights/ 保存模型文件和校验清单，运行环境使用 ../../environment/wk-musa-s5000.txt。

默认读取共享 dataset/imagenet-1k/val 和 hf_labels.csv，使用模型 AutoImageProcessor 对输入进行 384×384 预处理。共有 50,000 张验证图，1,000 类。

激活 wk 环境并选择一张物理卡后，从项目根目录运行 python -I -u classification/wk/models/vit-large-patch32-384/inference.py。入口完成数据读取、推理、输出转换与公共 classification/evaluate.py 评分。结果保存在模型 result/imagenet_val_*/，包括预测、指标、状态、日志、计时与显存统计。--limit 可限制样本数量。
