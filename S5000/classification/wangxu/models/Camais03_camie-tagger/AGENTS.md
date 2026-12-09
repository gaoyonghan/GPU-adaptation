

<!-- camie-project-scoring-exception -->
## Camie 多标签评分例外

用户明确批准 `Camais03/camie-tagger`、`Camais03/camie-tagger-v2` 沿用模型内多标签评分方案。
统一 inference.py 负责准备、推理、转换并调用 inference/camie_benchmark.py 的 score_run 评分。
结果格式为 standardized_multilabel/，验收报告 mAP、Micro-F1、Macro-F1、平均前向耗时。
这一例外不宣称公共单标签 classification/evaluate.py 能读取多标签结果；其余单标签模型仍使用公共入口。
两版当前均使用 Danbooru2022 固定分片全部 5,000 张，分别记录完整词表、标签映射、阈值与宏平均范围。
