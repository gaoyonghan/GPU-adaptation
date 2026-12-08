# C500 运行条件

从实际存放代码、权重和数据的项目根目录开始。例如项目放在 `/mnt/data/shuaige/model_inference_for_adaptation` 时，先执行 `cd /mnt/data/shuaige/model_inference_for_adaptation`。模型 README 会使用当前目录作为宿主机项目路径，并挂载到容器内的 `/project`。新结果会写入宿主机模型目录的 `result/mx-full_<UTC 时间戳>/`。

按[镜像清单](environment/images.csv)准备运行镜像，并补齐同版本的权重、数据和评测配置。模型 README 会提示输入需要额外挂载的宿主机目录。

| 任务 | 需要的配套文件 |
| --- | --- |
| 图像分类 | 项目 `dataset/` 和模型 `weights/`。两项 SPIDER 需要模型 README 中的专用数据挂载，使用原评测清单。 |
| 目标检测 | 使用批测框架的模型需要原项目下 `runs/mx-validation/detection61_20261205/framework/` 及对应 `jobs/<编号>/infer.json`、`eval.json`、`images.jsonl`。评测配置引用的 COCO 标注也要保留，部分标注位于历史 `result/` 内。作业号见模型 README。 |
| 图像分割 | `dataset/segmentation/` 的数据、清单和划分。依模型 README 使用原模型目录与统一评分入口。 |
| 掩码生成 | `dataset/` 内对应的数据集与索引。以模型 README 和成绩摘要的实际数据集为准。 |
| 深度估计 | `dataset/NYUv2` 或 `dataset/KITTI`，包括原划分、深度标注和评测脚本所需的目录结构。 |
| 图像特征提取 | 使用各模型的固定输入包和原 A100 基准目录 `result/comparison_001/a100/`，包含输入清单、逐图特征和对比所需元数据。路径见模型 README。 |
| 关键点检测 | `dataset/coco2017` 或 HPatches 对应评测数据，保持模型 README 展示的路径。 |
| 零样本分类 | 按模型 README 挂载原评测协议及文件，包括 ImageNet shard 校验记录、冻结类别和提示词。原生协议还需要 A100 基准配置。TIPSv2 的 20-NN 使用 ImageNet 的训练和验证分片。 |

[运行资产清单](runtime-assets.csv)登记了存放在原项目里的附加文件。镜像、数据和历史协议齐备后，仍应在新的部署目录试跑对应命令。
