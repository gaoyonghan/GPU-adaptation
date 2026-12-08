# 910B 深度估计验收

从模型索引选择模型，填写实例中的挂载路径并激活现有共享环境。推理、评分和指标登记按模型页面操作。 [模型索引](zehong/README.md) · [共享环境](zehong/environment/README.md) · [快速开始示例](zehong/models/apple--DepthPro-hf/README.md)

## 推理与评分范围

推理入口读取共享数据并保存逐图预测与索引。evaluate.py 使用这些预测和真实深度独立计算 AbsRel、RMSE、Log10、delta1/2/3，并记录成功、跳过和失败样本。支持的任务数据集协议包括 NYUv2、KITTI、DIODE 和 Sintel，每个模型实际支持范围以其 --help 和数据加载实现为准。

evaluation_config.json 描述数据路径和预测类型。米制深度、相对深度和相对逆深度采用各自协议，不能互换。具体裁剪、有效范围和尺度平移处理由公共评分器实现。结果目录包含 inference_output.json、inference_summary.json、evaluation_config.json，以及数据集子目录中的 inference_records.csv 和原始预测。评分后生成 summary.json 与 per_image_metrics.csv。

## 路径与结果

默认路径依据脚本位置解析，模型参数可指定权重、数据和输出。模型相对输入输出以模型目录为准。默认输出为 result/run_001，重复运行请选择新目录。评分示例使用绝对结果路径。

模型 README 给出其输入和评测限制。省略 --max-samples 使用完整声明划分，指定该参数用于功能检查。判断完成状态时同时核对样本数及错误记录。代码整理和迁移不构成新环境或新硬件上的推理验证。

### 评分迁移后的结果

若保存的运行配置仍指向原数据位置，可给 `evaluate.py` 传入 `--dataset-root /path/to/dataset`。真实深度和数据协议须与原评测一致。评分后检查成功、跳过和失败的样本数。
