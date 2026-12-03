# VisDrone2019-DET / val

ENOT-AutoDL/yolov8s_visdrone 的作者验证脚本使用 Ultralytics 8.0.199 的 `VisDrone.yaml`。该配置的验证集是官方 VisDrone2019-DET / val，包含 548 张图片。本次使用作者示例的 ENOT x2 权重。

- [作者验证示例](https://huggingface.co/ENOT-AutoDL/yolov8s_visdrone/tree/13f271161b7722569d28e17dd2797f4a4f574fc9)
- [Ultralytics 8.0.199 VisDrone.yaml](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.0.199/ultralytics/cfg/datasets/VisDrone.yaml)
- [VisDrone 官方发布](https://github.com/VisDrone/VisDrone-Dataset)

原始验证压缩包为 `VisDrone2019-DET-val.zip`，SHA256 为 `abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9`。目录保留原始图片和 TXT 标注、固定版本 YAML、其转换的 YOLO 标签和统一 COCO bbox 评分用标注。

该版本转换器排除 1,410 条 score=0 源标注，随后由同版本标签校验器读取，保留 38,759 个框。模型原始 10 类均参与评分，原始类别 ID 1–10 对应模型 ID 0–9。

桶目录为 `s3://shenligong/model inference for GPU adaptation/dataset/visdrone2019-det-val-enot/`。
