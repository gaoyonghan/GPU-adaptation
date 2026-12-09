# 检测模型统一输出接入清单（2026-11-01）

范围：主项目登记的62个目标检测 + 8个零样本检测，共70个。以下包括首次盘点证据和后续实现状态；格式导出不等于全部模型通过推理或统一评分验收。

## 三个固定评分入口（本轮更新）

计划分组：COCO 60个、LVIS 6个（23、64、65、67、69、70）、GriTS 2个（6、15）；25号指令定位与31号缺少已登记数据/运行入口保留边界事项。零样本63、66、68仍使用COCO。表格/行/列框AP仍使用COCO，不能因名称含table改用GriTS。

1号已有NV全量5000图评分与旧值一致；26号WIDERFace完整3226图已按新COCO口径评分。64号仅100图LVIS样本、6号仅100表GriTS样本验证；其余模型尚需逐数据集绑定GT。三种固定评分器内部不按模型编号分流。详细格式、命令和新旧口径边界见README；JSON每模型新增fixed_scoring记录实际状态。下方首次盘点保留为历史证据。

## 后续实现状态

剩余D/E/F/G特殊输出已接入同一个公共模块：25、26、27、32、35、38、39、54。15号在原生评测副本中补存预测，需下次推理验证；31号无已登记评测数据和运行入口，仍阻塞。累计69个模型有自动导出/捕获入口（包含63–70号全部零样本模型），其中68个有既有预测可验证。主项目修改，不增加独立模型脚本，不限定GPU厂商。详细验证结果在工作区 outputs/unified_detection_20261101/special_adapters/REPORT.md。


2026-11-01：A/B/C三类60模型已接入运行结束自动预测导出，60模型真实输出抽样通过，1/4/63/12号完成全量逐框无损对照。具体文件和使用边界见README。以下保留首次盘点证据；自动导出不等于GT和统一评分已经验收。

## 首次盘点结论

- 68个模型定位到已有预测文件，具体能否完整复用仍需逐图和类别映射验证；15号所选NV运行只发现逐表指标，31号历史跳过。
- 60个模型属于三种已有COCO形状输出（逐图detections、扁平列表、零样本predictions）。可共用框读取逻辑，但仍需状态/样本/标签/评测协议配置；不等于60个已通过统一评测。
- 其余8个有预测的模型分4种特殊表示：25/32/35/54、26、38/39、27。总计7个预测适配组，加2个状态组。
- 唯一已经做统一入口全量重评分验收的是1号DETR。其他模型的输出接入状态见本页顶部；未声称其他模型已完成统一重评分。
- 核查74份既有NV预测文件（包含12号valid/test、41号四个组合、70号历史不同路线）；每份前100条结构抽查，JSONL统计全文件行数，未将行数当成逐图片ID对齐证明。
- MX只定向读取16/53/70实际预测与状态，确认现用路线差异；本表不是全部MX运行结果最新统计。

## 可复用分组

| 组 | 输入形式 | 模型数 | 模型编号 | 代表模型 |
|---|---|---:|---|---|
| A | 逐图片 COCO 框记录 | 36 | 1,2,3,5,6,8,9,10,11,13,14,16,17,19,22,28,30,36,40,42,43,44,45,48,49,50,51,52,53,55,56,57,58,59,61,62 | 1 |
| B | COCO形状扁平列表 | 16 | 4,7,12,18,20,21,23,24,29,33,34,37,41,46,47,60 | 4 |
| C | 零样本 predictions 记录 | 8 | 63,64,65,66,67,68,69,70 | 63 |
| D | 像素角点/原生数组 | 4 | 25,32,35,54 | 32 |
| E | WIDERFace事件和框数组 | 1 | 26 | 26 |
| F | OmniDoc页面多边形 | 2 | 38,39 | 39 |
| G | WildDet3D二维+三维扩展 | 1 | 27 | 27 |
| H | 只发现评分结果 | 1 | 15 | 15 |
| I | 历史跳过 | 1 | 31 | — |

## 首次规范识别的边界（对应实现见README）

1. 27号实际排序分数出现1.2024184465，当前v1只接受[0,1]。需要将概率和排序分数语义分开，保留原值，不能为了通过校验裁剪成1。v2已支持有限排序分数；原v1评分包保持原校验。
2. LVIS（23/64/65/67/69/70）、WIDERFace26、SKU110K54不能只因字段像COCO就替换原评分。统一交换格式与统一评测口径是两件事，原生指标要保留，新增口径另命名。
3. 25号是指令目标定位，真实标注不是穷尽所有目标；不能随意补一个类别后把AP作为原任务等价指标。
4. 30号沿用作者batch8/padded-canvas评测坐标及其转换后targets；要绑定保存的annotation，不能悄悄换成另一套原始GT。
5. 6/15的GriTS、8/42的mask、27的3D、32/35的关键点等需保留辅助输出。统一bbox文件不代表整个任务完成。
6. 23号必须选映射后predictions.mt.json，37号保留cell/row/column分开指标，47号保留8类与3类两种范围，41号四个权重×数据组合分别建bundle。

## 首次建议接入次序（保留规划依据）

1. A组：已有1号范例，下一代表选3号（不同状态元数据/替代数据）；先接普通子集，6/8/30/42/48分别处理附加数据。
2. B组：4号COCO原生列表、12号字符串ID/双划分各选一个；特别检查已序列化的坐标/分数精度，不能声称与原生未舍入评分必然一致。
3. C组：63号COCO和64号LVIS分别验证，LVIS先确定独立评测配置。70号现用MX HF变体与旧NV Scenic分开。
4. D/E/F/G组：分别确认任务语义、GT与额外字段后接入；15号设计原生预测保存位置后再补跑；31号保留待恢复。

## 逐模型清单

这里“已有预测”只表示文件可读且字段已抽查；不是转换已完成。每行的脚本、行号、标注候选、预测绝对路径、覆盖证据、MX变体与特例详见同目录 detection_inventory.json。

| 编号 | 模型 | 组 | 已有预测 / 覆盖证据 | 坐标与映射 | 原评测/需保留事项 | 下一步 |
|---:|---|---|---|---|---|---|
| 1 | facebook/detr-resnet-50 | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 已验证（1号） |
| 2 | microsoft/table-transformer-detection | A | 已有；57125行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 3 | foduucom/stockmarket-pattern-detection-yolov8 | A | 已有；159行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 4 | Ultralytics/YOLOv8 | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 5 | hustvl/yolos-tiny | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 6 | microsoft/table-transformer-structure-recognition | A | 已有；93834行 | 表格裁剪图坐标xywh；不可直接当整页坐标 | 保留grits逐表结果及原表格crop/tokens/结构协议；bbox子集可统一，不能将bbox AP替代GriTS。 | 需专用协议确认 |
| 7 | Ultralytics/YOLO11 | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 8 | Anzhc/Anzhcs_YOLOs | A | 已有；2000行 | 原图像素xywh，来源脚本已完成转换 | detections内有segmentation RLE；bbox视图和mask副本分开，不删除原掩码。LaPa单目标脸替代集范围保留。 | 需专用协议确认 |
| 9 | foduucom/stockmarket-future-prediction | A | 已有；249行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 10 | valentinafevu/yolos-fashionpedia | A | 已有；1158行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 11 | facebook/detr-resnet-101 | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 12 | foduucom/table-detection-and-extraction | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | valid70张/test34张必须分开登记；native输出image_id是文件名stem，类别0/1，不能直接当新标注ID。 | 复用预测接入并对照 |
| 13 | Ultralytics/YOLO26 | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 14 | hustvl/yolos-small | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 15 | microsoft/table-transformer-structure-recognition-v1.1-all | H | 仅指标，需补存 | 原native表格crop坐标；未落盘预测 | 所选NV全量93834表仅保存per_table_metrics，未发现可复用框；MX补跑目录证据未完整定位，不作全服务器缺失结论。 | 补存预测后安排重跑 |
| 16 | tech4humans/yolov8s-signature-detector | A | 已有；419行 | 原图像素xywh，来源脚本已完成转换 | 当前suite选择PyTorch变体；实际MX旧全量419张已存在，未因变体再跑；复用时记录实际权重/路线。 | 复用预测接入并对照 |
| 17 | TahaDouaji/detr-doc-table-detection | A | 已有；439行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 18 | keremberke/yolov5m-license-plate | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 19 | Aryn/deformable-detr-DocLayNet | A | 已有；498行 | 原图像素xywh，来源脚本已完成转换 | 保存annotation.json与domain_mapping；competition_AP和pooled AP不是同一聚合，按域及pooled分开。 | 复用预测接入并对照 |
| 20 | kadirnar/Yolov10 | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 21 | ultralyticsplus/yolov8s | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 22 | nvidia/nemotron-page-elements-v3 | A | 已有；4999行 | 原图像素xywh，来源脚本已完成转换 | Nemotron公开组合数据不是完整官方域；各子任务和类别映射按原协议分开，不能只取当前登记的doclaynet分支。 | 复用预测接入并对照 |
| 23 | jameslahm/yoloe | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 使用predictions.mt.json的映射后LVIS ID，不误用RAM词表ID的predictions.json；保留LVIS非穷尽标注规则和maxDets300。 | 需专用协议确认 |
| 24 | keremberke/yolov8m-table-extraction | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 25 | racineai/UI-DETR-1 | D | 已有；1639行 | 原图像素xyxy/数组，需转换width/height | UI指令定位原输出无类别ID，原指标为oracle IoU/中心覆盖；只有目标框不等于穷尽目标标注，不能擅造单类AP当等价指标。 | 需专用协议确认 |
| 26 | AdamCodd/YOLOv11n-face-detection | E | 已有；3226行 | 原图像素xywh | JSONL保留高精度xywh；原评分先写8位小数TXT并按WIDER协议处理分数/ignore，COCO重评分属于新口径。 | 需专用协议确认 |
| 27 | allenai/WildDet3D | G | 已有扁平/页面预测；需coverage清单 | 原图像素xywh | 深层eval/detection_bbox/2D/detect_2D_results.json已有框，不能因顶层只有metrics误判需重跑；样本score=1.2024184465，v1的[0,1]限制不适用。 | 需专用协议确认 |
| 28 | nickmuchi/yolos-small-finetuned-license-plate-detection | A | 已有；350行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 29 | jameslahm/yolov10x | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 30 | yainage90/fashion-object-detection | A | 已有；5544行 | 作者batch8 padded-canvas还原后的评测坐标，须绑定所存targets/annotation | 作者batch8/padded-canvas目标还原是原评分协议；必须沿用保存annotation.json和targets，不擅自替换原始Parquet框；记录不等于已严格还原原图。 | 需专用协议确认 |
| 31 | erax-ai/EraX-NSFW-V1.0 | I | 历史跳过 | 未获得预测坐标 | 历史跳过，登记无可用预测；本轮不恢复推理。 | 先恢复任务 |
| 32 | qualcomm/MediaPipe-Hand-Detection | D | 已有；5000行 | 原图像素xyxy/数组，需转换width/height | 手框由关键点派生；bbox_xyxy及landmarks均保留，face/hand单类编码；不可丢弃手性和关键点评分。 | 需专用协议确认 |
| 33 | morsetechlab/yolov11-license-plate-detection | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 34 | foduucom/plant-leaf-detection-and-classification | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 35 | qualcomm/MediaPipe-Face-Detection | D | 已有；5000行 | 原图像素xyxy/数组，需转换width/height | 脸框与mesh/关键点同存；只抽取bbox不等于全部任务完成，保留landmarks辅助输出。 | 需专用协议确认 |
| 36 | PekingU/rtdetr_r50vd | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 37 | nvidia/nemotron-table-structure-v1 | B | 已有扁平/页面预测；需coverage清单 | native归一化xyxy；predictions.json已乘原图尺寸转像素xywh | 优先用已转换predictions.json；native文件是归一化xyxy；原规则只评cell/row/column(1/2/3)，保留逐类AP，不再筛框。 | 复用预测接入并对照 |
| 38 | PaddlePaddle/PP-DocLayoutV2 | F | 已有扁平/页面预测；需coverage清单 | 页面像素poly，经原官方几何规则转bbox | 现用原生Paddle→Omni页面7类协议；原始native与Omni poly存在转换，必须绑定各自输入哈希；MX后端仍未纳入可运行计划。 | 需专用协议确认 |
| 39 | PaddlePaddle/PP-DocLayoutV3_safetensors | F | 已有扁平/页面预测；需coverage清单 | 页面像素poly，经原官方几何规则转bbox | 现用Transformers→Omni7类；单独保留display/inline formula和阅读顺序等native信息，不能从已合并类别反推。 | 需专用协议确认 |
| 40 | unity/inference-engine-yolo | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 旧预测为ONNX路线；当前MX GPU路线暂缓，已有CPU/NV结果不能标成MX GPU通过。 | 复用预测接入并对照 |
| 41 | qihoo360/360LayoutAnalysis | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 每个模型权重×数据域是一份独立bundle（paper/report × academic/textbook）；四份评测结果不能合并成一次泛化AP。 | 复用预测接入并对照 |
| 42 | cmarkea/detr-layout-detection | A | 已有；4999行 | 原图像素xywh，来源脚本已完成转换 | 同时有bbox、masks、pixel_tp_fp_fn；保留原像素F1/GIoU/类别准确率补评分，bbox统一只是一条分支。 | 需专用协议确认 |
| 43 | PekingU/rtdetr_v2_r50vd | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 44 | hustvl/yolos-base | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 45 | keremberke/yolov5n-license-plate | A | 已有；1765行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 46 | TommyNgx/YOLOv10-Fire-and-Smoke-Detection | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 47 | foduucom/thermal-image-object-detection | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 权重14个输出类，实测8类；另有person/bicycle/car三类均值。固定范围分别输出，不因零分删除类别。 | 复用预测接入并对照 |
| 48 | nvidia/nemotron-graphic-elements-v1 | A | 已有；560行 | 原图像素xywh，来源脚本已完成转换 | 每框有native_class_id/class_name；取四个标准字段时把附加字段另存；PMC公开替代集类别定义保留。 | 复用预测接入并对照 |
| 49 | jameslahm/yolov10n | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 50 | SenseTime/deformable-detr | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 51 | keras-io/Object-Detection-RetinaNet | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | TensorFlow旧NV结果可作格式样例，当前MX后端未解决；格式适配不解决框架后端问题。 | 复用预测接入并对照 |
| 52 | keremberke/yolov8s-table-extraction | A | 已有；70行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 53 | Xenova/detr-resnet-50 | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 当前MX为显式PyTorch权重变体；旧NV ONNX与MX新权重不可直接当同路线精度对照。 | 复用预测接入并对照 |
| 54 | foduucom/product-detection-in-shelf-yolov8 | D | 已有；2936行 | 原图像素xyxy/数组，需转换width/height | native_xyxy_conf_class含0/1，原CSV只评label1(product)，保留empty输出；原评分inclusive+1几何/max_det1000与COCO100不等价。 | 需专用协议确认 |
| 55 | iitolstykh/YOLO-Face-Person-Detector | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | person/face任务来自WholeBody派生标注；保留子任务和原category映射，不视为80类COCO检测。 | 复用预测接入并对照 |
| 56 | facebook/detr-resnet-101-dc5 | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 57 | jozhang97/deta-swin-large | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 58 | kittendev/YOLOv8m-smoke-detection | A | 已有；4322行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 59 | atalaydenknalbant/Yolov13 | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 60 | keremberke/yolov5n-construction-safety | B | 已有扁平/页面预测；需coverage清单 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 61 | keremberke/yolov8m-protective-equipment-detection | A | 已有；3570行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 62 | PekingU/rtdetr_r101vd_coco_o365 | A | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留原样本划分、后处理参数、类别映射及原指标；接入后单独重评分核对。 | 复用预测接入并对照 |
| 63 | IDEA-Research/grounding-dino-base | C | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保存COCO提示词顺序/positive-map和原top300，统一导出不重新阈值筛选。 | 复用预测接入并对照 |
| 64 | google/owlvit-base-patch32 | C | 已有；19809行 | 原图像素xywh，来源脚本已完成转换 | LVIS19809图/1203类，neg_category_ids、not_exhaustive_category_ids及频次分组不可忽略；原maxDets300。 | 需专用协议确认 |
| 65 | google/owlv2-base-patch16-ensemble | C | 已有；19809行 | 原图像素xywh，来源脚本已完成转换 | LVIS非穷尽类别标注/频次组和提示词映射必须保留；不能直接套COCO100。 | 需专用协议确认 |
| 66 | IDEA-Research/grounding-dino-tiny | C | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | COCO开放词汇映射和top300按原协议保留。 | 复用预测接入并对照 |
| 67 | google/owlv2-large-patch14-ensemble | C | 已有；19809行 | 原图像素xywh，来源脚本已完成转换 | LVIS非穷尽类别标注/频次组和提示词映射必须保留；不能直接套COCO100。 | 需专用协议确认 |
| 68 | omlab/omdet-turbo-swin-tiny-hf | C | 已有；5000行 | 原图像素xywh，来源脚本已完成转换 | 保留OmDet原选择及top-k配置；输出统一不改变原阈值/NMS。 | 复用预测接入并对照 |
| 69 | google/owlv2-base-patch16 | C | 已有；19809行 | 原图像素xywh，来源脚本已完成转换 | LVIS非穷尽类别标注/频次组和提示词映射必须保留；不能直接套COCO100。 | 需专用协议确认 |
| 70 | google/owlvit-large-patch14 | C | 已有；19809行 | 原图像素xywh，来源脚本已完成转换 | 当前MX已有HF PyTorch变体19809图，与原NV Scenic路线分开；两种原始输出都在证据中，默认接入现用HF记录。 | 需专用协议确认 |

## 文件与证据

- detection_inventory.json 是逐模型机器可读清单，路径相对主项目；NV/MX绝对路径只作为本次核查证据，不应写成新服务器运行参数。
- 原始抽样/目录证据放在工作区 outputs/detection_inventory_20261101，不把大体积预测复制进代码包。
- 首次盘点未改运行代码；后续实现修改集中在 evaluation/detection/detection.py、bin/modelctl.py，以及既有缓存/重试接入口，具体状态见顶部。
