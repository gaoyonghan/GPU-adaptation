# S5000 目标检测

从 Git 仓库根目录执行 `cd S5000` 后使用以下命令。S5000 主机需配置 MUSA 驱动和 Docker 的 `mthreads` 运行时。运行账号需要读取部署资产并能在本模型的 `result/` 下写入。

## 1. 挂载部署资产和导入镜像

`S5000_ASSET_ROOT` 指向准备好的部署根目录。启动器从其 `detection/ldx/models/`（或 `detection/ludongxiao/models/`）读取权重和配套资源。默认数据根为 `$S5000_ASSET_ROOT/dataset`。按主机实际路径调整下例。

```bash
export S5000_ASSET_ROOT='/mnt/data/model inference for GPU adaptation'
IMAGE_DIR="$S5000_ASSET_ROOT/detection/ldx/environment"
IMAGE_ARCHIVE=s5000-detection-unified-1.0.tar.gz
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  DOCKER=(sudo docker)
fi
(
  cd "$IMAGE_DIR" &&
  sha256sum -c "$IMAGE_ARCHIVE.sha256" &&
  "${DOCKER[@]}" image load -i "$IMAGE_ARCHIVE"
)
```

`s5000-detection-unified:1.0` 已导入时，可直接进入下一节。镜像和依赖版本见[环境说明](ludongxiao/environment/README.md)。

## 2. 小样本推理

先用 `mthreads-gmi` 选一张空闲卡。下面以 Apple Core ML YOLOv3 的 COCO 2017 `val2017` 为例。换模型时，把 `MODEL_DIR` 最后一段替换成文末索引里的目录名。启动器按模型选择验证集。`GPU` 填物理卡号，容器内程序使用 `musa:0`。

```bash
mthreads-gmi
MODEL_DIR="detection/ludongxiao/models/apple-coreml-YOLOv3"
GPU=0  # 换成空闲物理卡号
bash detection/run-s5000.sh "$MODEL_DIR" "$GPU" smoke
```

`smoke` 只推理少量真实验证样本。可以按原协议给小样本评分的模型会同时生成评分文件。要求完整样本覆盖的评测流程会在 `shard_0/` 留下逐图输出，完整评分由 `full` 执行。

## 3. 全量推理与评测

```bash
bash detection/run-s5000.sh "$MODEL_DIR" "$GPU" full
```

启动器打印本次运行目录。每次运行在所选模型的 `result/s5000_full_*` 或 `result/s5000_smoke_*` 下产生新的结果，保留模型原有的评测划分和类别映射。标准 COCO 结果使用以下文件。

| 文件 | 内容 |
|---|---|
| `predictions.json` | 预测框、类别和置信度。框采用原图像素 `xywh` |
| `forward_timings.csv` | 逐图实际前向耗时 |
| `run.json` | 数据集、样本覆盖和前向计时汇总 |
| `inference_output.json` | 推理完成状态和标准评分输入索引 |
| `standardized_detection/metrics.json`、`evaluation_summary.json` | 评分结果。`AP` 是 IoU 0.50–0.95 的均值，`AP50` 对应 IoU 0.50。小数乘以 100 可转换为百分比 |

同一次运行有多个划分时，每个划分使用自己的结果子目录。不同模型的预热次数和计时范围见模型说明。小样本 AP 用于核对流程，报告模型指标时使用全量结果。

如需对已有的 COCO 结果重新评分，把 `RUN_DIR` 设为本次含有 `inference_output.json` 的目录。原生 LVIS、RefCOCO 和 WildDet3D 的评测见下方说明。

```bash
RUN_DIR="detection/ludongxiao/models/apple-coreml-YOLOv3/result/实际运行目录"
bash detection/run-s5000.sh --score "$RUN_DIR"
```

## 验证记录

索引中 121 个模型已在这套镜像上完成小样本验证，另对 5 个代表模型跑完全量推理和评测。Apple YOLOv3 示例的推理和单独评分命令均已在 S5000 上复核。[模型与验证记录](ludongxiao/environment/model_environment.csv)

<details>
<summary>数据目录和评测协议</summary>

- 项目数据默认读取 `$S5000_ASSET_ROOT/dataset/`。公共 COCO 2017 需要 `coco2017/val2017/` 和 `coco2017/annotations/instances_val2017.json`。WIDER FACE 读取 `wider_face/val/` 中的 `images/` 和 `annotations.json`。数据移到其他盘时，可在同一个启动命令前设置 `S5000_DATASET_ROOT=/数据根目录`，并保持索引所列的相对结构。[共享数据说明](../dataset/README.md)
- 标为“桶内”的模型依赖 S5000 上 `/mnt/afs/lijianxu/` 的原始权重、资源和数据。运行时读取对应模型的 `weights/`、`resources/` 等原部署资产。桶挂载在其他路径时，使用 `S5000_BUCKET_ROOT=/挂载根目录` 指向包含 `detection/`、`dataset/`、`env/` 的挂载目录。[桶内数据评测记录](ludongxiao/reports/bucket_batch_37_20261206/report.md)
- COCO 2017 官方标注不覆盖文档版面、动漫人脸、比赛目标、烟雾和安全帽等模型的专有类别。索引中标为“默认推理”的模型会输出预测和耗时。准备同批图像、同原图尺寸、同模型类别的 COCO bbox 标注后，可设置 `S5000_ANNOTATIONS=/绝对路径/annotations.json` 再运行。启动器会在日志中提示本次是否可评分。
- `google-owlv2-*`、`google-owlvit-*` 的 `full` 使用 LVIS v1，`jameslahm-yoloe` 的 `full` 使用 LVIS Fixed AP，原生结果写入 `native_lvis_metrics.json`。`facebook-deformable-detr-detic` 的原生结果写入 `lvis_metrics.json`。汇报这些模型时使用原生文件中的 AP 和 AP50。[LVIS 实现](ludongxiao/inference_common/score_native_lvis.py)
- `reza2kn-locateanything-3b-onnx-webgpu-int4` 通过 `--backend musa` 运行 RefCOCO UNC `val`，全量输出指代表达定位指标。`allenai-wilddet3d` 使用 InTheWild v3 `val` 和原生 3D IoU 评分，查看 `metrics.json` 和 `forward_timings.json`。[RefCOCO 说明](ludongxiao/models/reza2kn-locateanything-3b-onnx-webgpu-int4/README.md) · [WildDet3D 说明](ludongxiao/models/allenai-wilddet3d/README.md)
- `tiiuae-falcon-perception-300m` 的原部署记录为算子预检。本次提交覆盖完成模型推理的 121 个检测模型。

</details>

## 模型索引与所用数据集

<details>
<summary>展开 121 个模型</summary>

模型目录均位于 `detection/ludongxiao/models/`。桶内模型沿用其固定划分和权重组合。`DATASET_ROOT` 表示 `$S5000_ASSET_ROOT/dataset` 或 `S5000_DATASET_ROOT` 指向的根目录。

| 模型目录 | 数据集及划分 | 数据位置 | 评测 |
|---|---|---|---|
| [adamcodd-yolov11n-face-detection](ludongxiao/models/adamcodd-yolov11n-face-detection/README.md) | WIDER FACE val | `DATASET_ROOT/wider_face/val/` | COCO bbox |
| [allenai-wilddet3d](ludongxiao/models/allenai-wilddet3d/README.md) | WildDet3D InTheWild v3 val | `DATASET_ROOT/wilddet3d_val/` | WildDet3D 原生 3D |
| [anzhc-anzhcs_yolos](ludongxiao/models/anzhc-anzhcs_yolos/README.md) | LaPa test | `DATASET_ROOT/lapa/test/` | COCO bbox |
| [apple-coreml-YOLOv3](ludongxiao/models/apple-coreml-YOLOv3/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [armaggheddon-yolo11-document-layout](ludongxiao/models/armaggheddon-yolo11-document-layout/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | 默认推理，有匹配标注时评测 |
| [armvectores-yolov8n-handwritten-text-detection](ludongxiao/models/armvectores-yolov8n-handwritten-text-detection/README.md) | 作者手写文本检测集 test | `DATASET_ROOT/armvectores-handwritten-text-detection-test/` | COCO bbox |
| [aryn-deformable-detr-doclaynet](ludongxiao/models/aryn-deformable-detr-doclaynet/README.md) | ICDAR 2023 DocLayNet Competition | `DATASET_ROOT/doclaynet-icdar2023-competition/` | COCO bbox |
| [atalaydenknalbant-yolov13](ludongxiao/models/atalaydenknalbant-yolov13/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [ciasimbaya-objectdetection](ludongxiao/models/ciasimbaya-objectdetection/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [cmarkea-detr-layout-detection](ludongxiao/models/cmarkea-detr-layout-detection/README.md) | IBM DocLayNet Core test | `DATASET_ROOT/doclaynet_test/` | COCO bbox + 前景宏平均像素 F1 |
| [corzent-yolo11x-watermark-detection](ludongxiao/models/corzent-yolo11x-watermark-detection/README.md) | LLinked Sora Watermark test | `DATASET_ROOT/sora-watermark-dataset/` | COCO bbox |
| [davidsv-courtside-computer-vision-v1](ludongxiao/models/davidsv-courtside-computer-vision-v1/README.md) | Roboflow tennis-court-keypoints v1 valid（8 类） | `DATASET_ROOT/courtside-original-sources/` | COCO bbox |
| [dronefreak-visdrone-yolov26n](ludongxiao/models/dronefreak-visdrone-yolov26n/README.md) | VisDrone2019-DET val | `DATASET_ROOT/visdrone2019-det-val-dronefreak/` | COCO bbox |
| [dronefreak-visdrone-yolov8s](ludongxiao/models/dronefreak-visdrone-yolov8s/README.md) | VisDrone2019-DET val | `DATASET_ROOT/visdrone2019-det-val-dronefreak/` | COCO bbox |
| [enos-123-traffic-accident-detection-yolo11x](ludongxiao/models/enos-123-traffic-accident-detection-yolo11x/README.md) | Roboflow Traffic Accident Detection v1 val | `DATASET_ROOT/roboflow-traffic-accident-detection-v1-val/` | COCO bbox |
| [enot-autodl-yolov8s-visdrone](ludongxiao/models/enot-autodl-yolov8s-visdrone/README.md) | VisDrone2019-DET val | `DATASET_ROOT/visdrone2019-det-val-enot/` | COCO bbox |
| [facebook-deformable-detr-detic](ludongxiao/models/facebook-deformable-detr-detic/README.md) | LVIS v1 val | `DATASET_ROOT/lvis_v1/` | LVIS v1（见模型 README） |
| [facebook-detr-resnet-101](ludongxiao/models/facebook-detr-resnet-101/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [facebook-detr-resnet-101-dc5](ludongxiao/models/facebook-detr-resnet-101-dc5/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [facebook-detr-resnet-50](ludongxiao/models/facebook-detr-resnet-50/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [fcakyon-yolov5s-v7.0](ludongxiao/models/fcakyon-yolov5s-v7.0/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [foduucom-plant-leaf-detection-and-classification](ludongxiao/models/foduucom-plant-leaf-detection-and-classification/README.md) | PlantDoc Object Detection TEST（237 张固定子集） | `DATASET_ROOT/plantdoc_object_detection_test/` | COCO bbox |
| [foduucom-product-detection-in-shelf-yolov8](ludongxiao/models/foduucom-product-detection-in-shelf-yolov8/README.md) | SKU-110K_fixed test | `DATASET_ROOT/sku110k_test/` | COCO bbox + SKU-110K Challenge |
| foduucom-stockmarket-future-prediction | Roboflow build_chart v1（test） | 桶内（按模型归档配置） | COCO 边界框 |
| foduucom-stockmarket-pattern-detection-yolov8 | Roboflow Stock (`stock-pxex9`)（清洗后的 test） | 桶内（按模型归档配置） | COCO 边界框 |
| foduucom-table-detection-and-extraction | TableBorderNet（test；valid） | 桶内（按模型归档配置） | COCO 边界框 |
| foduucom-thermal-image-object-detection | FLIR ADAS Thermal（validation，8 类） | 桶内（按模型归档配置） | COCO 边界框 |
| [fuyucchi-yolov8-animeface](ludongxiao/models/fuyucchi-yolov8-animeface/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | 默认推理，有匹配标注时评测 |
| google-owlv2-base-patch16 | Large Vocabulary Instance Segmentation (LVIS) v1（validation） | 桶内（按模型归档配置） | LVIS v1 |
| google-owlv2-base-patch16-ensemble | Large Vocabulary Instance Segmentation (LVIS) v1（validation） | 桶内（按模型归档配置） | LVIS v1 |
| google-owlv2-large-patch14-ensemble | Large Vocabulary Instance Segmentation (LVIS) v1（validation） | 桶内（按模型归档配置） | LVIS v1 |
| google-owlvit-base-patch32 | Large Vocabulary Instance Segmentation (LVIS) v1（validation） | 桶内（按模型归档配置） | LVIS v1 |
| google-owlvit-large-patch14 | Large Vocabulary Instance Segmentation (LVIS) v1（validation） | 桶内（按模型归档配置） | LVIS v1 |
| hustvl-yolos-base | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| hustvl-yolos-small | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| hustvl-yolos-tiny | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| [idea-research-grounding-dino-base](ludongxiao/models/idea-research-grounding-dino-base/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [idea-research-grounding-dino-tiny](ludongxiao/models/idea-research-grounding-dino-tiny/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| iitolstykh-yolo-face-person-detector | COCO-WholeBody v1.0（validation，人脸和人物） | 桶内（按模型归档配置） | COCO 边界框 |
| jameslahm-yoloe | Large Vocabulary Instance Segmentation (LVIS) v1（作者 minival · yoloe-11s-seg-pf.pt） | 桶内（按模型归档配置） | LVIS Fixed AP |
| jameslahm-yolov10n | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| jameslahm-yolov10x | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| jozhang97-deta-swin-large | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| kadirnar-yolov10 | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017 · yolov10n.pt） | 桶内（按模型归档配置） | COCO 边界框 |
| [keremberke-yolov5m-garbage](ludongxiao/models/keremberke-yolov5m-garbage/README.md) | keremberke/garbage-object-detection valid | `DATASET_ROOT/garbage-object-detection/valid/` | COCO bbox |
| keremberke-yolov5m-license-plate | Vehicle Registration Plates v1（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| [keremberke-yolov5n-blood-cell](ludongxiao/models/keremberke-yolov5n-blood-cell/README.md) | keremberke/blood-cell-object-detection valid | `DATASET_ROOT/blood-cell-object-detection/valid/` | COCO bbox |
| keremberke-yolov5n-construction-safety | Construction Site Safety v1（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| [keremberke-yolov5n-football](ludongxiao/models/keremberke-yolov5n-football/README.md) | Football-Player-Detection valid | `DATASET_ROOT/football-object-detection/valid/` | COCO bbox |
| keremberke-yolov5n-license-plate | Vehicle Registration Plates v1（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| [keremberke-yolov8m-blood-cell-detection](ludongxiao/models/keremberke-yolov8m-blood-cell-detection/README.md) | keremberke/blood-cell-object-detection valid | `DATASET_ROOT/blood-cell-object-detection/valid/` | COCO bbox |
| [keremberke-yolov8m-csgo-player-detection](ludongxiao/models/keremberke-yolov8m-csgo-player-detection/README.md) | keremberke/csgo-object-detection valid | `DATASET_ROOT/csgo-object-detection/valid/` | COCO bbox |
| [keremberke-yolov8m-forklift-detection](ludongxiao/models/keremberke-yolov8m-forklift-detection/README.md) | keremberke/forklift-object-detection valid | `DATASET_ROOT/forklift-object-detection/valid/` | COCO bbox |
| [keremberke-yolov8m-hard-hat-detection](ludongxiao/models/keremberke-yolov8m-hard-hat-detection/README.md) | hard-hat-detection valid | `DATASET_ROOT/hard-hat-detection/valid/` | COCO bbox |
| [keremberke-yolov8m-plane-detection](ludongxiao/models/keremberke-yolov8m-plane-detection/README.md) | Overhead Plane Detector v4 valid | `DATASET_ROOT/overhead-plane-detector-v4-valid/` | COCO bbox |
| keremberke-yolov8m-protective-equipment-detection | Personal Protective Equipment v7（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| [keremberke-yolov8m-valorant-detection](ludongxiao/models/keremberke-yolov8m-valorant-detection/README.md) | keremberke/valorant-object-detection valid | `DATASET_ROOT/valorant-object-detection/valid/` | COCO bbox |
| [keremberke-yolov8n-csgo-player-detection](ludongxiao/models/keremberke-yolov8n-csgo-player-detection/README.md) | keremberke/csgo-object-detection valid | `DATASET_ROOT/csgo-object-detection/valid/` | COCO bbox |
| [keremberke-yolov8n-table-extraction](ludongxiao/models/keremberke-yolov8n-table-extraction/README.md) | Table Extraction PDF valid | `DATASET_ROOT/keremberke-table-extraction-val/` | COCO bbox |
| keremberke-yolov8s-table-extraction | Table Extraction PDF v2（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| kittendev-yolov8m-smoke-detection | Smoke100 v4（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| [leoxs22-manga-panel-detector-yolo26n](ludongxiao/models/leoxs22-manga-panel-detector-yolo26n/README.md) | Manga109-s v2026（全部可用页，frame + text） | `DATASET_ROOT/Manga109s_released_2026_05_21/` | COCO bbox |
| [lewiswatson-yolov8x-tuned-hand-gestures](ludongxiao/models/lewiswatson-yolov8x-tuned-hand-gestures/README.md) | Hand Gestures Dataset v7 valid | `DATASET_ROOT/Hand gestures dataset.v7-complete_v2_416x416.coco/valid/` | COCO bbox |
| [luxdelux7-forbiddenvision-models](ludongxiao/models/luxdelux7-forbiddenvision-models/README.md) | WIDER FACE val | `DATASET_ROOT/wider_face/val/` | COCO bbox |
| [microsoft-conditional-detr-resnet-50](ludongxiao/models/microsoft-conditional-detr-resnet-50/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| microsoft-table-transformer-detection | PubTables-1M Detection（官方 test） | 桶内（按模型归档配置） | COCO 边界框 |
| [midnightrunner-ultralytics](ludongxiao/models/midnightrunner-ultralytics/README.md) | WIDER FACE val | `DATASET_ROOT/wider_face/val/` | COCO bbox |
| morsetechlab-yolov11-license-plate-detection | License Plate Recognition v11（test · YOLO11x） | 桶内（按模型归档配置） | COCO 边界框 |
| [mosesb-best-comic-panel-detection](ludongxiao/models/mosesb-best-comic-panel-detection/README.md) | Manga109-s（外部全集，frame） | `DATASET_ROOT/Manga109s_released_2026_05_21/` | COCO bbox |
| [mozilla-ai-swimming-pool-detector](ludongxiao/models/mozilla-ai-swimming-pool-detector/README.md) | OSM Swimming Pools | `DATASET_ROOT/osm-swimming-pools/` | COCO bbox |
| [mshamrai-yolov8x-visdrone](ludongxiao/models/mshamrai-yolov8x-visdrone/README.md) | VisDrone2019-DET val | `DATASET_ROOT/visdrone2019-det-val/` | COCO bbox |
| [mudler-rfdetr-cpp-nano](ludongxiao/models/mudler-rfdetr-cpp-nano/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| nickmuchi-yolos-small-finetuned-license-plate-detection | License Plates Recognition v2（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| [nickmuchi-yolos-small-rego-plates-detection](ludongxiao/models/nickmuchi-yolos-small-rego-plates-detection/README.md) | Kaggle Car License Plate Detection v1（全集） | `DATASET_ROOT/kaggle-car-plate-detection/v1/` | COCO bbox |
| nvidia-nemotron-graphic-elements-v1 | ICPR 2022 ChartInfo PubMed Central (PMC)（固定 pmc_chartinfo_eval 子集） | 桶内（按模型归档配置） | COCO 边界框 |
| nvidia-nemotron-page-elements-v3 | IBM DocLayNet Core；InfoDet（官方 test；公开预览 test） | 桶内（按模型归档配置） | COCO 边界框 |
| nvidia-nemotron-table-structure-v1 | PubTables-1M Table Structure Recognition（test 固定样本） | 桶内（按模型归档配置） | COCO 边界框 |
| omlab-omdet-turbo-swin-tiny-hf | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| [omlab-vlm-fo1-3b-v01](ludongxiao/models/omlab-vlm-fo1-3b-v01/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [onnx-community-yolov10m](ludongxiao/models/onnx-community-yolov10m/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [onnx-community-yolov10s](ludongxiao/models/onnx-community-yolov10s/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [paddlepaddle-pp-doclayoutv3-safetensors](ludongxiao/models/paddlepaddle-pp-doclayoutv3-safetensors/README.md) | OmniDocBench v1.6 evaluation | `DATASET_ROOT/omnidocbench_eval/` | COCO bbox |
| [pekingu-rtdetr-r101vd-coco-o365](ludongxiao/models/pekingu-rtdetr-r101vd-coco-o365/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [pekingu-rtdetr-r50vd](ludongxiao/models/pekingu-rtdetr-r50vd/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [pekingu-rtdetr-r50vd-coco-o365](ludongxiao/models/pekingu-rtdetr-r50vd-coco-o365/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [pekingu-rtdetr-v2-r101vd](ludongxiao/models/pekingu-rtdetr-v2-r101vd/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [pekingu-rtdetr-v2-r50vd](ludongxiao/models/pekingu-rtdetr-v2-r50vd/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [perception365-vehiclenet-y26s](ludongxiao/models/perception365-vehiclenet-y26s/README.md) | Urban Vision Hackathon Dataset（UVH-26-MV val） | `DATASET_ROOT/UVH-26/` | COCO bbox |
| [piero2411-yolov8s-barcode-detection](ludongxiao/models/piero2411-yolov8s-barcode-detection/README.md) | Dynamsoft Verified Collection test（合成子集） | `DATASET_ROOT/Dynamsoft-barcode-qrcode-external-test-synthetic/` | COCO bbox |
| qihoo360-360layoutanalysis | OmniDocBench v1.6（学术页 · paper-8n.pt；教材页 · paper-8n.pt；学术页 · report-8n.pt；教材页 · report-8n.pt） | 桶内（按模型归档配置） | COCO 边界框 |
| [qualcomm-lightweight-face-detection](ludongxiao/models/qualcomm-lightweight-face-detection/README.md) | WIDER FACE val | `DATASET_ROOT/wider_face/val/` | COCO bbox |
| [qualcomm-yolox](ludongxiao/models/qualcomm-yolox/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [reza2kn-locateanything-3b-onnx-webgpu-int4](ludongxiao/models/reza2kn-locateanything-3b-onnx-webgpu-int4/README.md) | RefCOCO UNC val | `DATASET_ROOT/refcoco-benchmark/` | RefCOCO grounding |
| [rfdetr-soccernet](ludongxiao/models/rfdetr-soccernet/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | 默认推理，有匹配标注时评测 |
| [roboflow-rf-detr-large](ludongxiao/models/roboflow-rf-detr-large/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [ryanjames-yolo12l-person-seg](ludongxiao/models/ryanjames-yolo12l-person-seg/README.md) | COCO 2017 val2017（person 单类） | `DATASET_ROOT/coco2017/` | COCO bbox |
| [salesforce-gpa-gui-detector](ludongxiao/models/salesforce-gpa-gui-detector/README.md) | TargetFinder Legacy（71 张） | `DATASET_ROOT/targetfinder-legacy/` | COCO bbox |
| [sensetime-deformable-detr](ludongxiao/models/sensetime-deformable-detr/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [tahadouaji-detr-doc-table-detection](ludongxiao/models/tahadouaji-detr-doc-table-detection/README.md) | ICDAR 2019 cTDaR Track A test | `DATASET_ROOT/icdar2019_ctdar_tracka_test/` | COCO bbox |
| tech4humans-yolov8s-signature-detector | Signature Detection（test） | 桶内（按模型归档配置） | COCO 边界框 |
| thecluster-yolov11-coreml | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [tommyngx-yolov10-fire-and-smoke-detection](ludongxiao/models/tommyngx-yolov10-fire-and-smoke-detection/README.md) | ISFire-4 test | `DATASET_ROOT/isfire-4/` | COCO bbox |
| [uisikdag-football-players-detection](ludongxiao/models/uisikdag-football-players-detection/README.md) | Roboflow Football Players Detection v1 valid（4 类） | `DATASET_ROOT/roboflow-football-players-detection-v1/` | COCO bbox |
| [ultralytics-yolo11](ludongxiao/models/ultralytics-yolo11/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [ultralytics-yolo26](ludongxiao/models/ultralytics-yolo26/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [ultralytics-yolov5](ludongxiao/models/ultralytics-yolov5/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [ultralytics-yolov8](ludongxiao/models/ultralytics-yolov8/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| ultralyticsplus-yolov8s | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017） | 桶内（按模型归档配置） | COCO 边界框 |
| [underdogquality-yolo11s-pest-detection](ludongxiao/models/underdogquality-yolo11s-pest-detection/README.md) | IP102 Detection COCO | `DATASET_ROOT/ip102-detection-coco/` | COCO bbox |
| [unity-inference-engine-blaze-face](ludongxiao/models/unity-inference-engine-blaze-face/README.md) | COCO 2017 val2017（共享人脸补充标注） | `DATASET_ROOT/coco2017/` | COCO bbox |
| unity-inference-engine-yolo | Microsoft Common Objects in Context (COCO) 2017 Object Detection（val2017 · yolo11n.onnx（FP16）） | 桶内（按模型归档配置） | COCO 边界框 |
| [ustc-community-dfine-small-coco](ludongxiao/models/ustc-community-dfine-small-coco/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| [ustc-community-dfine-xlarge-coco](ludongxiao/models/ustc-community-dfine-xlarge-coco/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| valentinafevu-yolos-fashionpedia | Fashionpedia（validation） | 桶内（按模型归档配置） | COCO 边界框 |
| [wish44165-yolov12-bot-sort-reid](ludongxiao/models/wish44165-yolov12-bot-sort-reid/README.md) | Anti-UAV Track 3 val | `DATASET_ROOT/antiuav-track3/` | 逐帧 COCO bbox |
| [xenova-detr-resnet-50](ludongxiao/models/xenova-detr-resnet-50/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | COCO bbox |
| yainage90-fashion-object-detection | 作者发布的七分类 Fashion Object Detection (`fashion-object-detection`)（test） | 桶内（按模型归档配置） | COCO 边界框 |
| [yifeng-liu-rt-detr-finetuned-for-satellite-image-roofs-detection](ludongxiao/models/yifeng-liu-rt-detr-finetuned-for-satellite-image-roofs-detection/README.md) | Satellite Building Segmentation validation | `DATASET_ROOT/satellite-building-segmentation/` | COCO bbox |
| [yihong1120-construction-hazard-detection](ludongxiao/models/yihong1120-construction-hazard-detection/README.md) | COCO 2017 val2017（person 单类） | `DATASET_ROOT/coco2017/` | COCO bbox |
| [yolov5m-smoke](ludongxiao/models/yolov5m-smoke/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | 默认推理，有匹配标注时评测 |
| [yolov8n-hard-hat-detection](ludongxiao/models/yolov8n-hard-hat-detection/README.md) | Microsoft COCO 2017 val2017 | `DATASET_ROOT/coco2017/` | 默认推理，有匹配标注时评测 |

</details>
