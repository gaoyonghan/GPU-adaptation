# 910B 图像特征提取验收

从模型索引选择模型，填写实例中的挂载路径并激活现有共享环境。推理、评分和指标登记按模型页面操作。 [模型索引](zehong/README.md) · [共享环境](zehong/environment/README.md) · [快速开始示例](zehong/models/facebook--dinov2-small/README.md)

## 评测输入

输入包保留 `input_manifest.jsonl` 与清单引用的全部文件。两端应使用同一份清单和输入文件。ImageNet 1K 特征输入包从 ImageNet-1K 验证集中每类选取一张，共 1,000 张，覆盖全部类别并控制特征保存和传输成本。复现既有指标时使用该输入包的原有清单。其他数据包的样本范围见对应模型的资产清单。

## 比较两端结果

将 A100 和 910B 对同批输入生成的完整运行目录复制或挂载到评分机。目录中保留 summary.json、evaluation_config.json、input_manifest.jsonl、feature_index.jsonl 和 features/。模型页的评分示例以 A100 为基准，以 910B 为候选。只拿到一份特征结果时，按模型页做自比快速检查。

默认检查权重、样本标识、原始文件内容及特征定义。`--strict-inputs` 进一步核对有效预处理配置。评分器规范化已核实的元数据差异，例如 CONCH 变换字符串中的函数地址，并保留原始记录是否相同的判定。processor 文件和输入张量的哈希差异供诊断。相对 L2 的分母使用 A100 基准特征的范数。

## 验收

在 `comparison_summary.json` 核对匹配样本数、无效样本数、余弦相似度、L2 误差和相对 L2 误差。逐样本结果见 `image_similarity.csv`。平均前向耗时取自各端推理目录的 `summary.json` 中 `performance.forward_mean_ms_per_image`。
