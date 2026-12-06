

<!-- joytag-project-scoring-exception -->
`classification/wangxu/models/fancyfeast_joytag/` 采用项目内专属多标签评分方案。
该项目的 `inference.py` 负责准备、推理、输出转换，并调用
`inference/evaluate_multilabel.py` 完成多标签评分。
这是用户批准的 JoyTag 项目约定，允许该项目使用专属评测模块。
项目仍须维护统一推理入口、权重目录、结果目录、README 和环境映射。
