# 本次数据集：Roboflow / football-players-detection v1 / valid

| 项目 | 实际取值 |
|---|---|
| 数据集名称 | **football-players-detection** |
| 发布者 / workspace | Roboflow / roboflow-jvuqo |
| 项目ID | football-players-detection-3zvbc |
| 固定版本 | **v1**，2022-12-05生成 |
| 来源 | [https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/1](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/1) |
| 许可 | CC BY 4.0，保留原始README/引用 |
| 实际评分划分 | **原始完整valid：38张** |
| 标注数量 | **905个目标，4类** |
| 原始完整版本 | train612、valid38、test13，共663张；本次仅运行valid |
| 图片 | source/valid/images/ |
| 原始YOLO标签 | source/valid/labels/ |
| 评分标注 | annotations/instances_valid.json |
| 标注SHA256 | d3c17744b5643a09b3a5961ca7aa38960d734197e250c36cb639fe9a5b48c1d6 |
| 原包字节数 | 152230496 |
| 原包SHA256 | 66c54887b733e62020c3ee484998fae2eb084f64a447071f69181a68db86c60b |
| S5000目录 | `/home/ecs-user/model inference for GPU adaptation/dataset/roboflow-football-players-detection-v1` |
| 桶内对应目录 | `s3://shenligong/model inference for GPU adaptation/dataset/roboflow-football-players-detection-v1/` |

## 来源核对依据

固定原始权重的训练参数记录：`/content/datasets/football-players-detection-1/data.yaml`；训练日期2023-02-01、训练版本Ultralytics8.0.20、输入800，类别为ball、goalkeeper、player、referee。
本次选择同名v1公开原始数据源，类别完全一致、生成时间早于该checkpoint。核对证据保存在模型的 `sources/original_dataset_checkpoint_evidence.json`，导出自该权重的安全加载结果。来源数据API元数据与导出data.yaml保存于本数据目录。

发布者模型仓库没有包含原训练data.yaml或完整Roboflow项目URL，因此来源依据是checkpoint数据路径、版本名称、四类标签及时间的一致性，不能独立证明训练时的导出字节与当前导出包完全相同。没有用其他足球数据集冒充已证实的原始训练导出，也没有使用COCO2017兜底。

## 标注与评分类别

原始YOLO归一化中心xywh按原图宽高转为像素COCO xywh，类别只做source ID+1的无损编号转换，不合并角色，不裁剪、不筛图、不删除标注。所有905个框与Ultralytics8.0.25原生坐标转换核对通过。

| 模型/源类别ID | 评分category_id | 名称 | GT框数 |
|---:|---:|---|---:|
|0|1|ball|35|
|1|2|goalkeeper|27|
|2|3|player|754|
|3|4|referee|89|

原始划分的文件字节和解码RGB重复检查均记录于 `delivery_audit.json`。valid中与源train相同图片数：文件字节0，RGB像素0；未据此删图或重划分。
保留完整版本原包和原始划分用于溯源；本次只对valid推理和评分。`dataset_manifest.json`记录源文件逐个SHA256、划分数量及转换标注哈希。
