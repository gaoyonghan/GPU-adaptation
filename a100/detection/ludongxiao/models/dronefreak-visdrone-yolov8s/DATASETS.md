# 数据集名称：VisDrone2019-DET / val（validation）

本次优先使用作者明确指定的VisDrone原始数据集；未使用COCO2017。

| 项目 | 本次实际数据 |
|---|---|
| 准确名称 | **VisDrone2019-DET** |
| 划分 | **官方val（validation），完整548张** |
| 作者关联的HF数据源 | [Voxel51/VisDrone2019-DET](https://huggingface.co/datasets/Voxel51/VisDrone2019-DET) |
| 固定HF提交 | 3c3b9e9bd44c91121c1fc19fce428f0e6b71bba2 |
| 原始发布项目 | [VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset) |
| 原始验证包 | VisDrone2019-DET-val.zip，81,638,851字节 |
| 原包SHA256 | abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9 |
| 验证包传输镜像 | HoangTrungNguyen/VisDrone2019_training，固定提交1171593dec3847a842ddc03e0e0b917b1a0fe45f |
| 镜像文件 | data/VisDrone2019-DET-val.zip，与已核验的官方/Ultralytics验证包相同SHA256 |
| 计分GT | **38,759个框** |
| 模型/数据词表 | 11类；10类有GT，others没有计分GT |
| 排除的源标注行 | 1410行，按作者转换器的score=0/category0规则排除；原始行完整保留 |
| 图片 | source/images/ |
| 原始TXT | source/annotations/ |
| 作者规则生成的YOLO标签 | yolo/labels/val/ |
| COCO格式评分标注 | annotations/instances_val.json |
| 评分标注SHA256 | 9810dd2563f2abf4ed14cc3460e2ef641d8a93537c383719d649a69e5d9a534b |
| S5000目录 | `/home/ecs-user/model inference for GPU adaptation/dataset/visdrone2019-det-val-dronefreak` |
| 桶内对应目录 | `s3://shenligong/model inference for GPU adaptation/dataset/visdrone2019-det-val-dronefreak/` |

## 来源及转换

作者固定权重对应的[模型卡](https://huggingface.co/dronefreak/visdrone-yolov8s/blob/1aca1d6caa332a2f0f797bb1cdbf8b9aa9af9a9e/README.md)明确指向Voxel51/VisDrone2019-DET。
本次548个文件的名称、尺寸、字节数以及所有原始框、类别、遮挡/截断标志均与该HF固定提交中tags=val的记录逐一核对通过，完整参考位于provenance/hf_val_reference.json。

使用作者[VisDrone-dataset-python-toolkit转换器](https://github.com/dronefreak/VisDrone-dataset-python-toolkit/blob/256ca77f9f4875c25180d58db47d1d6a1d66ec0b/visdrone_toolkit/converters/visdrone_to_yolo.py)，固定提交256ca77f9f4875c25180d58db47d1d6a1d66ec0b：过滤score=0/category0和无效框，类别1～11映射至模型0～10，规范化参数限制至[0,1]并保存6位小数。随后将这些YOLO标签转换为像素COCO xywh，评分ID恢复1～11。所有38759个计分框均已核验转换一致。

## 类别

| 模型ID | 评分category_id | 名称 | GT数 |
|---:|---:|---|---:|
|0|1|pedestrian|8844|
|1|2|people|5125|
|2|3|bicycle|1287|
|3|4|car|14064|
|4|5|van|1975|
|5|6|truck|750|
|6|7|tricycle|1045|
|7|8|awning-tricycle|532|
|8|9|bus|251|
|9|10|motor|4886|
|10|11|others|0|

原始11类输出全部参与NMS及输出，不再映射为COCO的car/bus/truck。others无GT，COCOeval对此类AP未定义，整体AP仅平均有GT的10类。

## 本次评分口径

采用作者YOLO标签转换口径，不额外按忽略区域覆盖比例删除GT或预测。原始ignored-region行保存在原始TXT及annotations/excluded_native_rows.json中。
使用项目统一COCO bbox协议：IoU0.50～0.95、101recall点、maxDets=[1,10,100]。这不是VisDrone官方挑战赛的忽略区域评测实现；不能把本指标标成官方挑战赛得分。
作者模型卡给出的是test划分指标，本次是val，不能直接比较两者数值。

原始数据许可见上游CC BY-NC-SA 3.0说明。HF页头写cc-by-sa-3.0、版权正文写CC BY-NC-SA3.0；本交付保留来源说明并按上游许可标注。
逐文件SHA256及源转换器版本保存在dataset_manifest.json。原始数据、被排除原始标注行和派生评分文件均随数据目录交付。
