# Age-gender dual-task inference

模型 abhilash88/age-gender-prediction，固定 revision 197eea7efe525284e55f82d51368c43d18a7f5b2，权重与配置在 weights/，原始 model.py 保存在 inference/，哈希校验后加载。runtime.py 使用原始双头前向（CLS 特征），适配检查点的结构差异：保留并严格加载 vit.pooler，删除当前源码新加但前向不用、且权重不存在的 classifier。所有训练参数均 strict=True 加载；不新增随机年龄或性别头。

共享数据集 dataset/utkface，来源 vtsouval/utkface-cropped。固定本地 Arrow 文件哈希见 inference/data_spec.json。共 23,704 条，包含具体年龄和 Male=0/Female=1 标注。源划分为 train，模型在 UTKFace 上训练，重叠未核实；结果不代表独立测试集表现，不与模型卡公布成绩直接对比。

使用发布的 RGB 224×224 处理器。原始输出两列分别是年龄回归值和女性 sigmoid 概率，不能当作普通两类 logits。性别按 p_female>=0.5 预测 Female，否则 Male；男性概率为 1-p。保存原始年龄和作者 helper 的 round 后限制在 [0,100] 的年龄，分别计算 MAE、RMSE（年）；真值不截断。性别计算 Accuracy、F1 等，Top-5 不适用。

环境共用 classification/wk/environment/wk-musa-s5000.txt，创建、激活和选择单卡方法见该目录 README。从项目根目录执行：

    python -I -u classification/wk/models/age-gender-prediction/inference.py

默认 FP32、batch 32、0 数据加载进程，全部 23,704 条。--limit 33 为小批检查。
统一入口启动权重检查、数据准备、双任务推理、转换并调用公共 classification/evaluate.py；公共入口支持年龄标量回归协议及原有分类协议。
结果仅在本模型 result/utkface_train_*/ 或 result/smoke_*/，包括：
- predictions.jsonl：逐图原始年龄、报告年龄和性别概率。
- standardized_classification/：性别真值、预测、协议、公共评分。
- age_raw/、age_reported/：分别保存两种年龄输出的独立真值、预测及公共评分。
- summary.json、evaluation_summary.json：指标和计时汇总。
- run.log、status.json、run_record.json：日志、状态、启动参数。
