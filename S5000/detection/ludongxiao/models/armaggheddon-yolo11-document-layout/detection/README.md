# 检测统一评测

先看[总流程与参数说明](../README.md)：共用入口负责调度，下面的prepare_detection.py负责检测GT准备，score_*.py只计算固定协议指标。


当前方案（2026-11-02）：先在准备阶段对齐预测和真实标注，再由三个独立脚本评分。评分入口不读取模型编号、不按模型切换算法，也不执行推理。已有原生结果继续保留；采用新口径时另建结果目录。

## 项目结构

| 文件 | 职责 |
|---|---|
| detection.py | 已有预测导出、原生表格单元格捕获；兼容早期v1 COCO命令。 |
| prepare_detection.py | 准备和核对GT、图片ID、类别ID、坐标、完整图片/表格清单，生成评分包。格式差异只在这一阶段处理。 |
| scoring_common.py | 三种评分包的协议、哈希及完整性检查；不选择算法。 |
| score_coco.py | 固定COCO bbox AP/AP50/AP75及面积、召回、逐类别指标。 |
| score_lvis.py | 固定LVIS bbox AP，保留负类别、未穷尽类别及频次规则。 |
| score_grits.py | 固定GriTS Top/Con/Loc，按表格计算后取均值。 |
| detection_inventory.json / DETECTION_INVENTORY.md | 逐模型预测来源、转换状态、评测协议和待核对事项。 |

没有为每个模型新建评分脚本。模型后处理及数据转换由现有适配器负责，评分器只接受自己的固定格式，传错协议会报错，不会自动切换算法。

## 三类输入及适用范围

| 入口 | GT格式 | 预测格式 | 已登记模型的计划 |
|---|---|---|---|
| score_coco.py | COCO images/categories/annotations，含area/iscrowd | 四字段image_id/category_id/bbox/score，bbox为像素xywh | 60个候选，包含普通框检测、表格/行/列框检测和26号WIDERFace；逐数据集绑定仍需完成。 |
| score_lvis.py | LVIS；必须保留neg_category_ids、not_exhaustive_category_ids、frequency | 同样四字段像素xywh框 | 23、64、65、67、69、70。 |
| score_grits.py | 每张表的单元格行列跨度、文本和xyxy位置 | 同样的单元格表示，允许空预测列表 | 6、15。 |

表格框检测仍走COCO；只有表格结构的GriTS走单元格评分。零样本是模型使用方式，不决定评分格式：63、66、68使用COCO，LVIS数据的模型使用LVIS。25号指令定位不强行伪造成普通AP任务；31号仍无已登记的完整运行/数据入口。这两项保留为边界事项。

普通COCO固定IoU=0.50:0.05:0.95、101点召回采样、maxDets=[1,10,100]；LVIS固定maxDets=300。每个脚本对所有输入使用同一规则。AP类数值以0～1保存，无有效GT的指标为null。mAP_COCO只是AP别名，不把其他工具的同名mAP自动视为同口径。速度仍单独记录前向ms/图，评分耗时不能充当推理速度。

## 运行流程

1. 现有modelctl/bench完成模型推理及原后处理，公共模块保存standardized/预测交换文件。模型输出格式差异在这里转换，不增加前向计算。
2. 使用prepare_detection.py按选定数据集生成新评分包（共用prepare_scoring.py也可自动调用）；明确图片和类别对应关系，确认坐标及全部样本范围。
3. 显式运行对应的score_coco.py、score_lvis.py或score_grits.py。
4. 查看新评分包内metrics.json；原结果不覆盖。只有GT已对齐且完整范围验证通过的评分包才可作为该范围结果。

三个入口均为Python CPU评分工具，不依赖CUDA/MACA或固定GPU编号；输入可以来自NV、MX或其他设备。模型推理仍由各自GPU环境完成，不把CPU评分误记为CPU模型推理。

以下示例在项目根目录运行，路径请替换为实际位置。若目录有空格须加引号。

### COCO / LVIS

先准备binding.json。下面仅适用于原生图片ID和类别ID确实与GT相同的情况，不能未经核对照抄到其他模型：

~~~json
{
  "dataset": {"id": "coco2017_val", "split": "val2017", "scope": "full"},
  "annotation_coordinate_space": "original_image_pixels",
  "image_ids": "source_identity",
  "category_ids": "dataset_identity"
}
~~~

若图片或类别ID不同，应提供显式一对一映射，例如：

~~~json
{
  "dataset": {"id": "your_dataset", "split": "test"},
  "annotation_coordinate_space": "original_image_pixels",
  "image_ids": [{"annotation_id": 7, "prediction_source_id": "frame_name"}],
  "category_ids": {"0": 3}
}
~~~

image_ids映射必须覆盖本次全部GT图片，不能只写有预测框的图片；类别映射必须覆盖所有实际预测类别，不静默合并类别或删除未知类别。GT全部已选类别继续参加评分，漏检类别不会被从分母移除。

~~~bash
python project/evaluation/detection/prepare_detection.py coco \
  --exchange /结果/standardized \
  --annotations /数据/annotations.json \
  --binding /配置/binding.json \
  --output /结果/score_coco
python project/evaluation/detection/score_coco.py --bundle /结果/score_coco
~~~

GT在ZIP中时可加--annotation-member annotations/instances_val2017.json。LVIS把准备子命令coco换成lvis，运行score_lvis.py；绑定文件使用LVIS实际数据集和类别。LVIS原始元数据必须存在，不能用COCO默认值补齐。

扁平预测若缺独立的完成图片清单，不允许将“出现过预测的图片”当全量；先补齐经核对的清单及coverage_evidence（file、sha256）。即使通过校验，也只证明已显式选择的GT范围，不自动证明等于完整官方数据集。准备完整GT会使缺图问题直接暴露。

### WIDERFace：按已确认的新COCO口径

~~~bash
python project/evaluation/detection/prepare_detection.py wider \
  --exchange /26号结果/standardized \
  --dataset /数据/widerface_val \
  --output /26号结果/score_coco
python project/evaluation/detection/score_coco.py --bundle /26号结果/score_coco
~~~

转换器读取data/wider_face_split.zip及data/WIDER_val.zip。新规则为：完整验证集3226张；正面积且有效的人脸作为普通GT；invalid标记的正面积框映射为COCO crowd；非正面积条目不参与评分并记录数量。框不加1、不裁剪、不归一化分数。使用COCO maxDets=100。

这是项目新口径，不能将结果标为官方WIDER Easy/Medium/Hard，也不能与旧三项分数直接比较。NV与MX须使用同一份转换GT与同一评分协议。原Easy/Medium/Hard历史结果保留，新metrics与protocol明确标识new_metric_policy及official_wider_comparable=false。

### GriTS：直接保存原生单元格

6、15号的运行副本已增加grits_cells/和grits_scope.json：在原流程已经生成true_cells/pred_cells的位置保存，不重复模型前向，也不从COCO bbox推测GriTS结构。15号保持其原padding=2裁剪坐标，6号保持原图坐标。GT和预测在同一张表内必须使用同一坐标系。

~~~bash
python project/evaluation/detection/prepare_detection.py grits \
  --pairs /表格运行结果/grits_cells \
  --table-ids /表格运行结果/grits_scope.json \
  --dataset pubtables_structure_test \
  --output /表格运行结果/score_grits
python project/evaluation/detection/score_grits.py --bundle /表格运行结果/score_grits
~~~

pairs也可为JSONL，每条包含table_id、coordinate_space、ground_truth_cells、prediction_cells；单元格含row_nums、column_nums、bbox=[x1,y1,x2,y2]、cell_text。每个单元格的跨度必须是无重复的连续索引；不同预测单元格若有重叠，按原生GriTS的输入顺序写入网格，保留原单元格列表，不因重叠删表或删单元格。空预测cells=[]会按空网格评分，不能跳过该表。

必须有完整表格清单；缺失捕获或存在capture_error会拒绝评分，不能把部分结果当全量。历史运行若只保存指标、未保存单元格，不能由指标反推结果；下次用新运行目录捕获。已在本次MX全量运行中捕获原生单元格，完整评分状态以运行结果为准。现有归档源码、权重及共享官方源码未修改，修改只应用到运行副本。

## 结果文件

每份评分包：annotations.json、predictions.json、protocol.json；完成评分后写metrics.json，GriTS另有per_table_metrics.json。protocol记录格式版本、选定范围、映射、坐标、原输入来源及输入文件SHA256。metrics记录相同协议、指标、评测器版本或源文件哈希和inference_executed=false。准备必须写入新目录，避免覆盖历史结果。

已有standardized/是v2预测交换包，包含predictions.json、image_mapping.json、extras.jsonl、protocol.json；保留原辅助字段、空图和类别来源，scoring_ready=false是正常状态。只有经prepare_detection.py（或共用入口）成功绑定GT后，新评分包才是scoring_ready=true。

旧detection.py export/score仍支持model-eval/detection-coco-bbox/v1，供已有1号样例和历史对照使用；新流程使用三个score_*.py。不能把v2预测包直接交给任一评分器。

## 2026-11-01本地验证记录

- 1号DETR：已有NV COCO val2017全量5000张、500000框；新COCO入口12项指标与旧结果全部一致，最大差值0。
- 26号WIDERFace：已有NV预测3226张、367340框；按新COCO规则评分成功。AP=0.3389560579、AP50=0.5966730191。原Easy/Medium/Hard仍为历史口径。
- 64号LVIS：已有NV预测100张样本、29988框、1203类；新入口运行通过，负类别/非穷尽标注规则有单元测试。不是全量LVIS验收。
- 6号GriTS：已有NV预测和原XML/words重建100张表的原生单元格，其中15张并非满分；Top/Con/Loc逐表与历史值均一致，最大差值0。未重跑GPU推理。
- 截至上述2026-11-01本地验证阶段，其余模型已记录计划协议，但当时尚未逐数据集完成GT绑定与新口径全量评分。不能将“输出适配已接入”解释为“全部统一评分已完成”。

验证产物位于主工作区outputs/unified_scoring_20261101/，与代码包分开放置。该目录记录2026-11-01本地验证；2026-11-02已部署MX并修复、验证全量批次，详见 outputs/detection_full_20261101/repair_20261102。

## 依赖及开源实现

COCO需要numpy、pycocotools；LVIS使用项目内已有官方源码及其numpy、scipy、pycocotools、tqdm依赖，评分入口不导入可视化模块；GriTS使用项目内已有官方源码，依赖numpy、PyMuPDF；WIDER准备读图尺寸需要Pillow。准备和评分不自动修改模型环境。

- COCO API：https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py
- LVIS API：https://github.com/lvis-dataset/lvis-api/blob/master/lvis/eval.py
- GriTS：https://github.com/microsoft/table-transformer/blob/main/src/grits.py

实际使用的是项目内源码/本机安装版本，哈希写入结果，不能仅用网页main分支代表运行版本。GriTS只沿用已有PyMuPDF兼容处理：Rect输入转tuple，未改评分公式。

## 2026-11-02 全量适配修复

修改保持在现有模块；推理权重与归档脚本未改写。准备层新增或修复：

- 16/53/70：识别 PyTorch 变体的嵌套全量导出路径；16号输出写入本次可写目录。
- 30：复用原生 annotation.json 的框与类别，仅根据已保存图像哈希补图片标识；不改其原生 padded-canvas 评分坐标。
- 54：核对原CSV哈希及重写CSV的逐行内容，转换xyxy为连续坐标xywh；保留empty/product预测，empty无GT不计入COCO类均值。新结果不是原挑战赛inclusive +1 AP。
- 60：支持清单中 archive + annotation_member 的GT声明。
- 27：使用已封存的COCO3D准备代码获得2D框；原ignore2D显式映射COCO crowd，非正面积框记录后排除。此为项目COCO 2D新口径，不是原3D或proximity AP。
- 39：沿用已验收的7类Omni映射与官方GT预处理，记录被排除类别和多对一语义映射；无新增NMS、裁框或前向。
- 19：一个GT负宽度框仅在保存的四个矩形顶点及面积均能互相验证时规范方向；protocol保存修正前后坐标，不改原始数据。
- 15：允许原生预测单元格重叠，使用同一官方网格构建方式。

评分异常会写failed终态。重评分优先验证当前模型环境能否导入评分依赖，再尝试独立评分环境；不固定GPU厂商。旧score_*目录不覆盖，新尝试使用时间戳目录。32/35原始Qualcomm流程明确使用CPUExecutionProvider；评分成功不能表述为GPU推理成功。


### 标注绑定与结果对照（2026-11-02）

- 标注的图像ID和类别ID相同不代表同一套GT。COCO 2017的4、7、20、21、29号明确使用注册的原始标注归档，保留crowd、area和原始坐标；不使用YOLO归一化标签重建的GT替代。
- 41号各权重/数据分支只绑定预测文件同目录的ground_truth.json。paper与report类别集合不同，禁止跨分支取GT。
- 12号valid/test各自标记数据划分；46号实际数据名称为ISFire-4，旧目录别名dfire_replacement不等于数据集名称。
- 评分算法仍只有固定COCO、LVIS、GriTS三套。原生YOLO AP、LVIS fixed-AP及SKU原生评分仅作独立历史参照，不冒充统一指标；不能为了吻合旧数值改动统一评分规则。
- report.py生成的METRICS.csv按“模型、输出分支、数据集、split、metric、protocol”逐行记录分数（fraction），AP与AP50分开，禁止只按模型编号或通用mAP标签合并。
- 9号旧表中的沐曦0.23%对应AP50，统一AP约0.093%。旧表NV 0.13%的原始运行出处尚未核实，不直接计算跨卡差异。
- 只重算已有预测时使用既有direct_full_task.py的--score-only；可重复提供--source-directory精确选择需要重算的分支。未选分支沿用旧结果；scoring_history及新时间戳评分目录保留旧记录。

以上绑定与评分处理不依赖GPU厂商，不修改模型推理、权重或预测文件。
