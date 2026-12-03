# Overhead Plane Detector v4（raw images）/ valid

数据由 SkyBot Cam 发布，许可为 CC BY 4.0。模型作者在 Hugging Face 发布的 `keremberke/plane-detection` 提供此数据集。此次使用 `full` 配置的完整验证划分 `data/valid.zip`，含 50 张图、45 个 `planes` 框和 5 张无标注图。

- [作者模型卡](https://huggingface.co/keremberke/yolov8m-plane-detection)
- [Hugging Face 数据集固定提交](https://huggingface.co/datasets/keremberke/plane-detection/tree/3cde19e1bd95af17f0bd5b24cec75b249814b0f4)
- [Roboflow Overhead Plane Detector v4](https://universe.roboflow.com/skybot-cam/overhead-plane-detector/dataset/4)

目录含 `valid.zip`、50 张原图、源 COCO JSON 和评分用 JSON。原始图像、边框和类别 `0: planes` 均保留。评分用 JSON 将标注 ID 从 0–44 改为 1–45，因为 COCOeval 用 0 表示未匹配。原始 JSON 单独保留，完整哈希见 `dataset_manifest.json`。

桶目录为 `s3://shenligong/model inference for GPU adaptation/dataset/overhead-plane-detector-v4-valid/`。
