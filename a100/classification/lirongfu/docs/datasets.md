# 分类数据集与评测范围

本项目使用 43 个原始数据目录，覆盖 58 个模型。来源按数据集去重；模型选择的划分和数量见第二张表。这里只更新说明，不改变输入清单和已有结果。

年份注明其含义：论文/挑战年份与 HF 分发仓库创建年份分开；仓库创建时间不代表图像采集时间。`n.d.` 表示所查发布材料未提供可核实日期，具体访问情况见 `dataset_sources.json`。HF 元数据核查日期为 2026-12-01，其中 `checked_revision` 是本次查询的发布页面版本，不冒充本地下载版本。

## 数据来源

| 数据目录 | 数据集/分发版 | 年份及依据 | 入选理由 |
|---|---|---|---|
| `dataset/elpv` | [bardroh/elpv-el-defects](https://huggingface.co/datasets/bardroh/elpv-el-defects) | [2018](https://github.com/zae-bayern/elpv-dataset)；原始 ELPV 基准论文 | 电致发光太阳能电池图像带缺陷标签，直接覆盖光伏缺陷识别；使用发布版 test 的 512 张图像。 |
| `dataset/dewa_dog_emotion` | [Dewa/Dog_Emotion_Dataset_v2](https://huggingface.co/datasets/Dewa/Dog_Emotion_Dataset_v2) | [2023](https://huggingface.co/api/datasets/Dewa/Dog_Emotion_Dataset_v2)；HF 分发仓库创建年份 | 犬只情绪图像具有对应的四类标签，使用发布者划出的 800 张 test，避免重新随机划分。 |
| `dataset/kaggle_celebrity_face` | [Kaggle Celebrity Face Recognition Dataset](https://www.kaggle.com/datasets/bhaveshmittal/celebrity-face-recognition-dataset) | [n.d.](https://www.kaggle.com/datasets/bhaveshmittal/celebrity-face-recognition-dataset)；所查发布材料无可核实的首次发布日期 | 人脸身份目录可映射模型的 19 个身份类别；沿用此前分层划出的 360 张清单，评估闭集身份识别。 |
| `dataset/infobay_mri` | [InfoBayAI/mri_clinical_reports_without_findings_medical_nlp](https://huggingface.co/datasets/InfoBayAI/mri_clinical_reports_without_findings_medical_nlp) | [2026](https://huggingface.co/api/datasets/InfoBayAI/mri_clinical_reports_without_findings_medical_nlp)；HF 分发仓库创建年份 | MRI 图像及检查部位信息用于器官/解剖部位分类；仅保留现有 21 条可映射标注，属于小规模任务验证。 |
| `dataset/indoor_scene` | [keremberke/indoor-scene-classification](https://huggingface.co/datasets/keremberke/indoor-scene-classification) | [2023](https://huggingface.co/api/datasets/keremberke/indoor-scene-classification)；HF 分发仓库创建年份 | 室内场景图片对应房间类型；两个模型分别使用可映射到其类别表的固定 test 记录，避免强行补造类别。 |
| `dataset/animal15` | [monikasengar/animal_image_classification](https://huggingface.co/datasets/monikasengar/animal_image_classification) | [2025](https://huggingface.co/api/datasets/monikasengar/animal_image_classification)；HF 分发仓库创建年份 | 动物照片用于动物类别识别；从发布版 train 中按各模型已有标签映射选取记录，检测模型按原适配规则转换为图像级类别。 |
| `dataset/breast_external_benchmark` | [as-cle-bert/breastcanc-ultrasound-class](https://huggingface.co/datasets/as-cle-bert/breastcanc-ultrasound-class) | [2024](https://huggingface.co/api/datasets/as-cle-bert/breastcanc-ultrasound-class)；HF 分发仓库创建年份 | 乳腺超声良恶性标签用于二分类；实际输入为发布train全647张。沿用原评分规则忽略预测label=2，历史644张参与评分，3张被排除。 |
| `dataset/brain_tumor_binary` | [Cayanaaa/BrainTumorDatasets](https://huggingface.co/datasets/Cayanaaa/BrainTumorDatasets) | [2025](https://huggingface.co/api/datasets/Cayanaaa/BrainTumorDatasets)；HF 分发仓库创建年份 | 采用 MRI 肿瘤/无肿瘤二分类配置，发布者 binary/test 的 810 张与模型输出语义一致。 |
| `dataset/imagenet_1k_val` | [ImageNet-1K，validation，50,000张](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) | [2012](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)；ILSVRC2012 数据版本 | ILSVRC2012 的 1000 类、50000 张验证集用于通用视觉分类骨干比较；九个模型复用相同图像和类别顺序。 |
| `dataset/sd_faces` | [Kaggle SD Faces（faces-dataset-using-stable-diffusion-v14）](https://www.kaggle.com/datasets/bwandowando/faces-dataset-using-stable-diffusion-v14) | [n.d.](https://www.kaggle.com/datasets/bwandowando/faces-dataset-using-stable-diffusion-v14)；所查发布材料无可核实的首次发布日期 | Stable Diffusion 生成人脸用于检验合成人脸检出能力；2536 张记录均属合成类，该准确率仅是此类检出比例。 |
| `dataset/indian_food` | [rajistics/indian_food_images](https://huggingface.co/datasets/rajistics/indian_food_images) | [2022](https://huggingface.co/api/datasets/rajistics/indian_food_images)；HF 分发仓库创建年份 | 印度菜品照片具有菜品标签，与食物分类任务匹配；使用已固定 test 的 941 张图像。 |
| `dataset/deepfake-and-real-images` | [manjilkarki/deepfake-and-real-images，Dataset/Test，10,905张（官方现成Test划分）](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) | [n.d.](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images)；所查发布材料无可核实的首次发布日期 | 真假人脸图像匹配深伪二分类任务；使用发布压缩包 Dataset/Test 的 10905 张清单。 |
| `dataset/ahcd` | [AHCD / mloey1/ahcd1，官方csvTestImages/csvTestLabel测试文件，3,360张](https://www.kaggle.com/datasets/mloey1/ahcd1) | [n.d.](https://www.kaggle.com/datasets/mloey1/ahcd1)；所查发布材料无可核实的首次发布日期 | 28 类阿拉伯手写字符与字符分类输出匹配；使用 csvTestImages/csvTestLabel 中 3360 张测试图，不混入训练文件。 |
| `dataset/cifake` | [batgre/CIFAKE](https://huggingface.co/datasets/batgre/CIFAKE) | [2023](https://arxiv.org/abs/2303.14126)；数据论文首次预印本 | 真实 CIFAR 风格图像与生成图像形成真假二分类；现有 test 清单为 19996 张，指标仅用于此数据分布。 |
| `dataset/cledoux_gender` | [cledoux42/GenderClassify](https://huggingface.co/datasets/cledoux42/GenderClassify) | [2023](https://huggingface.co/api/datasets/cledoux42/GenderClassify)；HF 分发仓库创建年份 | 由模型发布者提供的性别图像分类数据，沿用固定 test 的 1554 条和原标签约定。 |
| `dataset/animals141` | [sharansmenon/animals141](https://www.kaggle.com/datasets/sharansmenon/animals141) | [n.d.](https://www.kaggle.com/datasets/sharansmenon/animals141)；所查发布材料无可核实的首次发布日期 | 动物类别目录与作者 Animals151 评测代码对应；保留作者过采样及分层切分得到的 1812 条测试记录。 |
| `dataset/dangerous_insects` | [tarundalal/dangerous-insects-dataset](https://www.kaggle.com/datasets/tarundalal/dangerous-insects-dataset) | [n.d.](https://www.kaggle.com/datasets/tarundalal/dangerous-insects-dataset)；所查发布材料无可核实的首次发布日期 | 农田害虫图像及种类标签与模型的昆虫识别目标一致；保留作者协议中的 714 条测试记录。 |
| `dataset/smoking` | [sujaykapadnis/smoking](https://www.kaggle.com/datasets/sujaykapadnis/smoking) | [n.d.](https://www.kaggle.com/datasets/sujaykapadnis/smoking)；所查发布材料无可核实的首次发布日期 | 吸烟/非吸烟图像与吸烟识别目标一致；标签来自文件名前缀，沿用作者评测切分的 224 条。 |
| `dataset/vehicle_classification` | [marquis03/vehicle-classification](https://www.kaggle.com/datasets/marquis03/vehicle-classification) | [n.d.](https://www.kaggle.com/datasets/marquis03/vehicle-classification)；所查发布材料无可核实的首次发布日期 | 十类车辆图片与模型类别表匹配；合并发布 train/val 后按作者协议划出固定 400 条测试记录。 |
| `dataset/yoga_pose` | [amohankumar/yoga-pose-classification-dataset](https://www.kaggle.com/datasets/amohankumar/yoga-pose-classification-dataset) | [n.d.](https://www.kaggle.com/datasets/amohankumar/yoga-pose-classification-dataset)；所查发布材料无可核实的首次发布日期 | 瑜伽姿态类别目录可匹配姿态图像分类输出；保留作者标签清洗、重采样及切分后的 1203 条测试记录。 |
| `dataset/fruit_vegetable` | [Nattakarn/fruit-and-vegetable-image-recognition](https://huggingface.co/datasets/Nattakarn/fruit-and-vegetable-image-recognition) | [2024](https://huggingface.co/api/datasets/Nattakarn/fruit-and-vegetable-image-recognition)；HF 分发仓库创建年份 | 水果蔬菜类别图像与模型输出匹配；使用发布版 test 的 623 条。 |
| `dataset/body_shape_v2` | [agentlans/flux-studio-personas](https://huggingface.co/datasets/agentlans/flux-studio-personas) | [2026](https://huggingface.co/api/datasets/agentlans/flux-studio-personas)；HF 分发仓库创建年份 | 含人物图像及描述的公开数据用于体型类别代理测试；1293 条标签来自已有映射，合成人物分布不代表真实人群泛化能力。 |
| `dataset/ipo_images_v2` | [gtfintechlab/ipo-images](https://huggingface.co/datasets/gtfintechlab/ipo-images) | [2026](https://huggingface.co/api/datasets/gtfintechlab/ipo-images)；HF 分发仓库创建年份 | IPO 文件图像对应招股材料图像类型识别；使用已冻结的 5000 条 train 记录检验同一输入上的跨设备一致性。 |
| `dataset/utkface` | [vtsouval/utkface-cropped](https://huggingface.co/datasets/vtsouval/utkface-cropped) | [2017](https://susanqq.github.io/UTKFace/)；数据作者引用的 CVPR 论文 | 人脸图像带年龄和性别标注，可分别映射性别或年龄组模型；23704 条发布单一 train 划分为三个模型共享。 |
| `dataset/rsna_breast_subset` | [toufiqmusah/rsna-medcial-imaging-subsets](https://huggingface.co/datasets/toufiqmusah/rsna-medcial-imaging-subsets) | [2026](https://huggingface.co/api/datasets/toufiqmusah/rsna-medcial-imaging-subsets)；HF 分发仓库创建年份 | 乳腺影像及诊断标签对应乳腺风险识别；使用公开镜像中已固定的 291 条子集，不能代表完整 RSNA 比赛测试集。 |
| `dataset/anime_aesthetic` | [aipracticecafe/curated-danbooru-2026](https://huggingface.co/datasets/aipracticecafe/curated-danbooru-2026) | [2026](https://huggingface.co/api/datasets/aipracticecafe/curated-danbooru-2026)；HF 分发仓库创建年份 | 动漫图像及其已有分档标签用于美学等级分类的代理测试；固定 2000 条，不等同于连续评分模型的原始相关系数评测。 |
| `dataset/scut_fbp5500` | [MnLgt/scut-fbp5500](https://huggingface.co/datasets/MnLgt/scut-fbp5500) | [2018](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release)；数据作者引用的 ICPR 论文 | 人脸美感评分可按现有阈值映射吸引力分类标签；使用发布的 2200 张 test，阈值映射属于本项目分类协议。 |
| `dataset/ai_deepfake_real` | [prithivMLmods/AI-vs-Deepfake-vs-Real](https://huggingface.co/datasets/prithivMLmods/AI-vs-Deepfake-vs-Real) | [2025](https://huggingface.co/api/datasets/prithivMLmods/AI-vs-Deepfake-vs-Real)；HF 分发仓库创建年份 | AI/深伪/真实三类标注与模型输出匹配；使用已固定的 15980 条 train 记录，不将其解释为独立留出测试。 |
| `dataset/aiornot` | [competitions/aiornot](https://huggingface.co/datasets/competitions/aiornot) | [2023](https://huggingface.co/api/datasets/competitions/aiornot)；HF 分发仓库创建年份 | 公开有标签的真假图像用于 AI 图像识别；当前采用 train 的 18618 张，隐藏标签的竞赛 test 未参与。 |
| `dataset/waste10` | [omasteam/waste-garbage-management-dataset](https://huggingface.co/datasets/omasteam/waste-garbage-management-dataset) | [2025](https://huggingface.co/api/datasets/omasteam/waste-garbage-management-dataset)；HF 分发仓库创建年份 | 垃圾图像可映射到模型的废弃物类别；当前3000条来自发布train的19762条，是冻结的兼容类别子集。 |
| `dataset/birds525` | [yashikota/birds-525-species-image-classification](https://huggingface.co/datasets/yashikota/birds-525-species-image-classification) | [2024](https://huggingface.co/api/datasets/yashikota/birds-525-species-image-classification)；HF 分发仓库创建年份 | 鸟类细粒度标签与模型类别体系对应；使用公开 BIRDS525 分发版 test 的 2625 张，类别数以实际映射为准。 |
| `dataset/bone_fracture` | [Hemg/bone-fracture-detection](https://huggingface.co/datasets/Hemg/bone-fracture-detection) | [2024](https://huggingface.co/api/datasets/Hemg/bone-fracture-detection)；HF 分发仓库创建年份 | 骨折/非骨折影像与模型二分类目标一致；使用发布者唯一 train 划分8863张，属于公开训练资料上的测量。 |
| `dataset/deepfake_vs_real` | [prithivMLmods/Deepfake-vs-Real](https://huggingface.co/datasets/prithivMLmods/Deepfake-vs-Real) | [2025](https://huggingface.co/api/datasets/prithivMLmods/Deepfake-vs-Real)；HF 分发仓库创建年份 | 模型发布者提供的真假图像用于深伪识别；两个模型共享固定8000条train输入，保留相同的图像解码及标签映射。 |
| `dataset/_fashion_mnist` | [zalando-datasets/fashion_mnist](https://huggingface.co/datasets/zalando-datasets/fashion_mnist) | [2017](https://github.com/zalandoresearch/fashion-mnist)；原始数据发布论文 | 十类灰度服饰图与模型类别一致；当前仍为60000张train记录，10000张test是后续独立评测应采用的划分。 |
| `dataset/_mnist` | [ylecun/mnist](https://huggingface.co/datasets/ylecun/mnist) | [1998](https://doi.org/10.1109/5.726791)；LeCun 等原始文档识别论文年份 | 十类手写数字与模型类别一致；当前仍为60000张train记录，10000张test应另建评测协议后使用。 |
| `dataset/multilabel_geoscenenet` | [prithivMLmods/Multilabel-GeoSceneNet-16K](https://huggingface.co/datasets/prithivMLmods/Multilabel-GeoSceneNet-16K) | [2025](https://huggingface.co/api/datasets/prithivMLmods/Multilabel-GeoSceneNet-16K)；HF 分发仓库创建年份 | 自然地理场景图像对应模型场景类别；使用16033条train清单，按已有单标签适配协议计算Top-1，不等同于多标签mAP。 |
| `dataset/_trashnet` | [garythung/trashnet](https://github.com/garythung/trashnet) | [2016](https://github.com/garythung/trashnet)；作者 CS229 项目年份 | 六类垃圾实物照片与分类目标一致；当前5054条由2527张原图及其缩放副本组成，是两个视图的记录数而非5054个独立对象。 |
| `dataset/open_scene` | [prithivMLmods/OpenScene-Classification](https://huggingface.co/datasets/prithivMLmods/OpenScene-Classification) | [2025](https://huggingface.co/api/datasets/prithivMLmods/OpenScene-Classification)；HF 分发仓库创建年份 | 开放场景分类图像与模型场景类别对应；使用公开train的16345条，未另行抽取新测试集。 |
| `dataset/chest_ct` | [dorsar/lung-cancer](https://huggingface.co/datasets/dorsar/lung-cancer) | [2024](https://huggingface.co/api/datasets/dorsar/lung-cancer)；HF 分发仓库创建年份 | 肺部CT类别标签对应医学影像分类任务；使用已固定的295张test图像。 |
| `dataset/historical-page-public-sample` | [UFAL small_data_samples](https://github.com/ufal/atrium-page-classification/tree/vit/small_data_samples) | [n.d.](https://github.com/ufal/atrium-page-classification/tree/vit/small_data_samples)；所查发布材料无可核实的首次发布日期 | 作者发布的small_data_samples覆盖历史页面内容类别；当前229张作为公开样例子集，只支持该子集结果比较。 |
| `dataset/stanford_dogs` | [RMASD/stanford-dogs](https://huggingface.co/datasets/RMASD/stanford-dogs) | [2011](https://vision.stanford.edu/aditya86/ImageNetDogs/)；Stanford Dogs 原始论文 | 细粒度犬种标签与犬种分类模型对应；使用标准test的8580张，保持原犬种ID映射。 |
| `dataset/facial_skin_conditions_v2` | [UniqueData/dermatology-dataset-acne-redness-and-bags-under-the-eyes](https://huggingface.co/datasets/UniqueData/dermatology-dataset-acne-redness-and-bags-under-the-eyes) | [2023](https://huggingface.co/api/datasets/UniqueData/dermatology-dataset-acne-redness-and-bags-under-the-eyes)；HF 分发仓库创建年份 | 公开皮肤面部图像具有痤疮/泛红/眼袋等类型信息，用于面部特征代理分类；30条只支持小样本功能验证。 |
| `dataset/decent_scan` | [DamarJati/NSFW-filter-DecentScan](https://huggingface.co/datasets/DamarJati/NSFW-filter-DecentScan) | [n.d.](https://huggingface.co/datasets/DamarJati/NSFW-filter-DecentScan)；所查发布材料无可核实的首次发布日期 | 成人内容识别图像与NSFW分类任务对应；保留4000条train清单和已有标签映射，原发布仓库当前需访问权限。 |

## 模型协议

| 模型 | 数据引用 | 已用划分 | 样本量 | 项目优先级 |
|---|---|---|---|---|
| Bazaar/cv_solar_panel_defect_detection | `elpv` | test | 512 | P2 |
| Dewa/dog_emotion_v3 | `dewa_dog_emotion` | test | 800 | P2 |
| Ganesh-KSV/vit-face-recognition-1 | `kaggle_celebrity_face` | 本项目固定分层20%清单（seed=42），360张 | 360 | P2 |
| InfoBayAI/resnet18-mri-anatomy-classifier | `infobay_mri` | train | 21 | P3 |
| JuanMa360/room-classification | `indoor_scene` | test | 1558 | P2 |
| OSCF/TrapperAI-v02.2024 | `animal15` | train | 382 | P2 |
| Parveshiiii/breast-cancer-detector | `breast_external_benchmark` | HF train全647张输入；历史评分排除3个预测label=2，分母644 | 644 | P2 |
| ShimaGh/Brain-Tumor-Detection | `brain_tumor_binary` | test | 810 | P2 |
| SixAILab/nepa-base-patch14-224-sft | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| Sumsub/Sumsub-ffs-synthetic-1.0_sd_5 | `sd_faces` | 合成人脸目录固定2536张，单一AI类 | 2536 | P3 |
| Vishaltiwari2019/food_classifier_one | `indian_food` | test | 941 | P2 |
| apple/AIM-3B | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| ashduino101/furry-species-classification | `animal15` | train | 1417 | P2 |
| ashish-001/deepfake-detection-using-ViT | `deepfake-and-real-images` | 发布压缩包 Dataset/Test，10905张 | 10905 | P2 |
| asyafalni/arabichar-v3 | `ahcd` | csvTestImages 及 csvTestLabel，3360张 | 3360 | P2 |
| boluobobo/ItsNotAI-ai-detector-v2 | `cifake` | test | 19996 | P2 |
| capcheck/ai-image-detection | `cifake` | test | 19996 | P2 |
| cledoux42/GenderNew_v002 | `cledoux_gender` | test | 1554 | P2 |
| dima806/animal_151_types_image_detection | `animals141` | 作者过采样（random_state=83）后分层test_size=0.2；冻结1812条 | 1812 | P2 |
| dima806/farm_insects_image_detection | `dangerous_insects` | 作者过采样（random_state=83）后分层test_size=0.4；冻结714条 | 714 | P2 |
| dima806/smoker_image_classification | `smoking` | 作者过采样（random_state=83）后分层test_size=0.2；冻结224条 | 224 | P2 |
| dima806/vehicle_10_types_image_detection | `vehicle_classification` | 合并train/val，作者过采样后分层test_size=0.25；冻结400条 | 400 | P2 |
| dima806/yoga_pose_image_classification | `yoga_pose` | 作者过采样（random_state=83）后分层test_size=0.4；冻结1203条 | 1203 | P2 |
| flatmoon102/fruits_and_vegetables_image_classification | `fruit_vegetable` | test | 623 | P2 |
| glazzova/body_complexion | `body_shape_v2` | train | 1293 | P3 |
| gtfintechlab/ipomine-yolov8-classifier | `ipo_images_v2` | train | 5000 | P2 |
| gxl97714/real-estate-classifier-Gab | `indoor_scene` | test | 140 | P2 |
| hungdang1610/gender | `utkface` | train | 23704 | P2 |
| ianpan/mammoscreen | `rsna_breast_subset` | 公开影像子集中的固定291条 | 291 | P3 |
| imatag/stable-signature-bzh-detector-resnet18 | `cifake` | test | 19996 | P2 |
| jameslahm/lsnet_b | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| kawaimasa/kawai-aesthetic-scorer-convnextv2 | `anime_aesthetic` | train | 2000 | P3 |
| nvidia/MambaVision-L2-512-21K | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| ongkn/attraction-classifier | `scut_fbp5500` | test | 2200 | P2 |
| onnx-community/age-gender-prediction-ONNX | `utkface` | train | 23704 | P2 |
| prithivMLmods/AI-vs-Deepfake-vs-Real-v2.0 | `ai_deepfake_real` | train | 15980 | P2 |
| prithivMLmods/AIorNot-SigLIP2 | `aiornot` | 发布train的有标签18618张 | 18618 | P2 |
| prithivMLmods/Augmented-Waste-Classifier-SigLIP2 | `waste10` | train | 3000 | P2 |
| prithivMLmods/Bird-Species-Classifier-526 | `birds525` | test | 2625 | P2 |
| prithivMLmods/Bone-Fracture-Detection | `bone_fracture` | 发布train，8863张 | 8863 | P2 |
| prithivMLmods/Deepfake-Detect-Siglip2 | `deepfake_vs_real` | 发布train中冻结8000条 | 8000 | P2 |
| prithivMLmods/Deepfake-Detection-Exp-02-22 | `deepfake_vs_real` | 发布train中冻结8000条 | 8000 | P2 |
| prithivMLmods/Fashion-Mnist-SigLIP2 | `fashion_mnist` | train-00000-of-00001.parquet，60,000 个训练样本；不是官方 10,000 张测试划分 | 60000 | P1 |
| prithivMLmods/Mnist-Digits-SigLIP2 | `mnist` | train-00000-of-00001.parquet，60,000 个训练样本；不是官方 10,000 张测试划分 | 60000 | P1 |
| prithivMLmods/Multilabel-GeoSceneNet | `multilabel_geoscenenet` | 发布train，16033条；沿用单标签适配 | 16033 | P2 |
| prithivMLmods/Trash-Net | `trashnet` | 原图与缩放图两个压缩包，固定 5,054 个记录；不等同于目标目录原有 431 张测试子集 | 5054 | P3 |
| prithivMLmods/open-scene-detection | `open_scene` | 发布train，16345张 | 16345 | P2 |
| subh71/medical | `chest_ct` | test | 295 | P2 |
| timm/inception_v4.tf_in1k | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| timm/mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| timm/naflexvit_base_patch16_par_gap.e300_s576_in1k | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| timm/vit_base_patch16_rope_reg1_gap_256.sbb_in1k | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| timm/vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k | `imagenet_1k_val` | ImageNet-1K validation，50,000 张，原类别顺序 | 50000 | P1 |
| touchtech/fashion-images-gender-age | `utkface` | train | 23704 | P2 |
| ufal/vit-historical-page | `historical-page-public-sample` | 公开 small_data_samples 子集，229 张；不是官方完整 5,449 张测试清单 | 229 | P3 |
| valentinocc/dog-breed-classifier | `stanford_dogs` | test | 8580 | P2 |
| varun1505/face-characteristics | `facial_skin_conditions_v2` | train | 30 | P3 |
| whizystems/NSFW-filterization | `decent_scan` | train | 4000 | P2 |

### 标签适配

- InfoBayAI/resnet18-mri-anatomy-classifier：先限定MRI；head/brain→Brain，neck/cervical→Cervical Spine，spine→Whole Spine，pelvic→Pelvic，shoulder→Right Shoulder。最后一项没有独立左右侧标注支持，属于代理标签。
- Parveshiiii/breast-cancer-detector：原协议ignore_pred_label=2：647张全部推理，预测为2的样本不参与评分；历史排除3张、剩644张。排除数依赖预测，不保证新运行仍为3。
- glazzova/body_complexion：优先读取body_type；否则从prompt的build描述映射hulk/overweight/skinny/ordinary。该标签来自文本规则，未做独立人工体型确认。
- imatag/stable-signature-bzh-detector-resnet18：当前CIFAKE输入按无目标水印处理；这是无目标水印样本的判别正确率，不能当作真假图像准确率或完整水印检测灵敏度。
- kawaimasa/kawai-aesthetic-scorer-convnextv2：aesthetic_tier/tier/label/score的C/B/A/S/SS或0..4映射到五档；不计算连续美学回归误差。
- ongkn/attraction-classifier：beauty_score >= 3.0映射pos，否则neg；阈值为本项目二分类协议，不是SCUT作者原始回归指标。
- touchtech/fashion-images-gender-age：年龄<18为child，否则adult；与原gender组合成model-{male/female}-{child/adult}。
- varun1505/face-characteristics：acne→acne，redness→skin redness，bags→puffy eyes；使用原发布类型字段。

## 子集和训练资料的使用说明

- ImageNet 的九个模型使用同一50000张验证集。其他数据集的发布test、train、作者重划分和本项目代理子集在上表分别列出，不能混称为标准测试集。
- 五个 dima806 模型沿用作者笔记中的目录遍历、RandomOverSampler(random_state=83)及分层比例；现在读取此前冻结的样本清单，不在每次推理时重抽。重采样样本条数不等同于独立原图数。
- MNIST/Fashion-MNIST 当前为60000张train；TrashNet为原图与缩放图合计5054条；waste10为3000/19762条；UFAL为229张公开样例。这些选择用于沿用已有设备比较输入，不是独立泛化性能的充分证明。乳腺超声输入647张全集，历史644张评分来自预测标签排除规则，不能当成缺3张数据。
- MRI21条、面部特征30条、美学/体型代理标签、单类合成人脸和RSNA291条的代表性有限。扩展数据或改标签需要新的协议和结果，不能覆盖原结果后称同一次测试。
- Top-1 为现有单标签协议下的正确数/样本数；年龄分组、美学分档、多标签转单标签和检测转分类均属于显式适配。发布数据有评分值或多标签时，统一Top-1不等于作者原指标。
- 公共分类评分复用 [scikit-learn accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html)。样本等权计数适合当前单标签目标；类别映射和排除规则先按协议固定，再交给标准实现计分，避免各模型各写一套公式。

## 项目复核优先级

P1：共享通用基准或已有明确标准test可纠偏的模型；P2：有任务专用公开输入的模型；P3：小样本、代理标签、训练分片或重复视图为主的模型。这是项目工作建议，不是官方模型排名。每个模型的原因与下一步写在 `model_priorities.json`。本次不重新评测；未来更换范围必须另存协议和结果。
