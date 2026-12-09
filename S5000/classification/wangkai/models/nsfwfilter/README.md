# sanali209/nsfwfilter

权重来源 https://huggingface.co/sanali209/nsfwfilter ，固定提交 64a6c48f57721d3a9f28021fe24a9c0af7b9ce2b。weights/ 保存实际模型文件与校验清单。运行环境使用 ../../environment/wk-musa-s5000.txt。

共享数据为 dataset/NSFW-MultiDomain-Classification 的 26,483 条记录。标签按近似规则映射：anime drawing 和 neutral 为 general，hentai 和 porn 为 explicit，sexy 为 sensitive。训练与评测数据是否重叠未独立审计。

激活 wk 环境并选择一张物理卡后，从项目根目录运行 python -I -u classification/wk/models/nsfwfilter/inference.py。入口自动完成数据准备、推理、输出转换和公共 classification/evaluate.py 评分。运行结果保存在 result/nsfw_multidomain_*/，包含预测、指标、状态、日志、耗时和显存统计。--limit 可限制样本数，原始数据按类别排列。
