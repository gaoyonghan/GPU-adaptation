# dima806/ai_vs_real_image_detection

权重来自 https://huggingface.co/dima806/ai_vs_real_image_detection ，固定提交 5d647683672ffd0080441f4e8b4345934c44cc61。weights/ 存放实际使用的模型文件及校验清单。运行环境为 ../../environment/wk-musa-s5000.txt。

默认读取共享 dataset/CIFAKE/test-00000-of-00001.parquet，共 20,000 条测试记录。源标签 0 FAKE 映射到模型 1 FAKE，源标签 1 REAL 映射到模型 0 REAL。运行时核对标签名称及各分片 SHA-256。图片通过模型仓库 AutoImageProcessor 预处理。

模型训练与此测试集可能存在重叠，尚未独立审计。CIFAKE 图片为 32×32，评测覆盖其所含图像域及生成方式。

激活 wk-musa-s5000 环境，选择一张物理卡后，从项目根目录执行 python -I -u classification/wk/models/ai_vs_real_image_detection/inference.py。入口完成数据读取、推理、输出转换与公共 classification/evaluate.py 评分。结果保存在模型 result/cifake_test_*/，包含预测、指标、运行状态、日志与计时。--limit 可限制样本数量，需注意数据按标签排序。二分类的 Top-5 由公共评分协议标记为不适用。
