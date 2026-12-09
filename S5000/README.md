# S5000 模型适配

| 任务 | 入口 |
| --- | --- |
| 目标检测 | [运行和评测](detection/README.md) |
| 图像特征提取 | [运行和 A100 对比](image-feature-extraction/README.md) |
| 图像分类 | [分类说明](classification/zhangqiao/README.md) |
| 零样本分类 | [零样本分类说明](Zero-shot-classification/README.md) |
| 关键点检测 | [关键点检测说明](Keypoint_Detection/README.md) |

从仓库根目录执行 `cd S5000`，再按任务 README 准备环境。目标检测和图像特征提取按[项目结构规范](../PROJECT_STRUCTURE.md)保留贡献者和模型目录。设置 `S5000_ASSET_ROOT` 为包含 `detection/`、`image-feature-extraction/` 和 `dataset/` 的部署根目录即可读取原部署资产。数据集的路径见[共享数据说明](dataset/README.md)。
