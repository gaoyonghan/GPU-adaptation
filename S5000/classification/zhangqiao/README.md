# S5000 图像分类

在项目根目录使用 Bash，准备所选模型的 `weights/`、对应数据集和统一镜像包。各模型使用本页的统一命令，模型目录名和数据路径见文末索引。

## 1. 导入镜像

使用 `classification/zhangqiao/environment/` 里的离线镜像包，切换到其他机器时需同时保留s5000-classification-unified-1.0.tar.gz和s5000-classification-unified-1.0.tar.gz.sha256。所有的分类模型都适用该镜像包。在同一终端依次执行以下步骤。先进入包含 classification/ 和 dataset/ 的项目根目录。项目迁移后，将下面的 cd 路径换成新项目根目录。镜像已导入时，仍需执行 cd 和 PROJECT 赋值，随后可直接进入小样本推理。

```bash
cd "/mnt/data/model inference for GPU adaptation" || return 2 2>/dev/null || exit 2
PROJECT="$(pwd -P)"
IMAGE_DIR="$PROJECT/classification/zhangqiao/environment"
IMAGE_ARCHIVE=s5000-classification-unified-1.0.tar.gz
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

## 2. 小样本推理

用 `mthreads-gmi` 查看空闲 GPU。以下以 ResNet-34 为例，换模型时按模型索引调整目录名和数据路径。

```bash
MODEL_DIR="$PROJECT/classification/zhangqiao/models/microsoft_resnet-34"
DATASET="$PROJECT/dataset/imagenet-1k"
GPU=6
LAUNCHER=run-s5000.sh
bash "$MODEL_DIR/$LAUNCHER" "$DATASET" "$GPU" smoke
```

## 3. 全量推理与评测

```bash
bash "$MODEL_DIR/$LAUNCHER" "$DATASET" "$GPU" full
```

启动脚本会调用公共 `classification/evaluate.py`，并在模型目录的 `result/` 下生成本次运行的 `evaluation_summary.json`。如需单独重新评分，在已挂载项目的容器内运行 `python -B /workspace/classification/evaluate.py --run-dir <运行目录>`。推理耗时记录在本次运行的 `inference_summary.json` 或模型对应的耗时文件中。

<details>
<summary>模型索引与评测协议</summary>

## 模型表

模型名称按目录排序，权重放在对应模型的 `weights/` 下。第三列列出模型实际读取的数据目录，第二列是传给启动脚本的相对路径。

| 模型目录 | 传给脚本的数据路径 | 数据集或子目录 |
|---|---|---|
| Bazaar__cv_solar_panel_defect_detection | `dataset` | `elpv/` |
| Devarshi--Brain_Tumor_Classification | `dataset/Brain-Tumor-Classification/Testing` | `Brain-Tumor-Classification/Testing/` |
| Dewa__dog_emotion_v3 | `dataset` | `dewa_dog_emotion/` |
| EdBianchi_vit-fire-detection | `dataset/SmokeFire` | `SmokeFire/` |
| Ganesh-KSV__vit-face-recognition-1 | `dataset` | `kaggle_celebrity_face/` |
| Illia56_Illia56-Military-Aircraft-Detection | `dataset/Military-Aircraft-Detection` | `Military-Aircraft-Detection/` |
| InfoBayAI__resnet18-mri-anatomy-classifier | `dataset` | `infobay_mri/` |
| JuanMa360__room-classification | `dataset` | `indoor_scene/` |
| OSCF__TrapperAI-v02.2024 | `dataset` | `animal15/` |
| Parveshiiii__breast-cancer-detector | `dataset` | `breast_external_benchmark/` |
| RavenOnur--Sign-Language | `dataset/Sign_Language_MNIST` | `Sign_Language_MNIST/` |
| ShimaGh__Brain-Tumor-Detection | `dataset` | `brain_tumor_binary/` |
| SixAILab__nepa-base-patch14-224-sft | `dataset` | `imagenet_1k_val/` |
| Sumsub__Sumsub-ffs-synthetic-1.0_sd_5 | `dataset` | `sd_faces/` |
| Vishaltiwari2019__food_classifier_one | `dataset` | `indian_food/` |
| aaraki_vit-base-patch16-224-in21k-finetuned-cifar10 | `dataset/cifar-10-batches-py` | `cifar-10-batches-py/` |
| amrul-hzz--watermark_detector | `dataset/scenery_watermarks` | `scenery_watermarks/` |
| apple_coreml-FastViT-MA36 | `dataset/imagenet-1k` | `imagenet-1k/` |
| apple_mobileclip_s0_timm | `dataset/imagenet-1k` | `imagenet-1k/` |
| apple_mobilevitv2-1.0-imagenet1k-256 | `dataset/imagenet-1k` | `imagenet-1k/` |
| ashduino101__furry-species-classification | `dataset` | `animal15/` |
| ashish-001__deepfake-detection-using-ViT | `dataset` | `deepfake-and-real-images/` |
| asyafalni__arabichar-v3 | `dataset` | `ahcd/` |
| boluobobo__ItsNotAI-ai-detector-v2 | `dataset` | `cifake/` |
| capcheck__ai-image-detection | `dataset` | `cifake/` |
| cledoux42__GenderNew_v002 | `dataset` | `cledoux_gender/` |
| dima806__animal_151_types_image_detection | `dataset` | `animals141/` |
| dima806__farm_insects_image_detection | `dataset` | `dangerous_insects/` |
| dima806__smoker_image_classification | `dataset` | `smoking/` |
| dima806__vehicle_10_types_image_detection | `dataset` | `vehicle_classification/` |
| dima806__yoga_pose_image_classification | `dataset` | `yoga_pose/` |
| dima806_mushrooms_image_detection | `dataset/Mushroom-Species/dataset` | `Mushroom-Species/dataset/` |
| edadaltocg--resnet18_cifar100 | `dataset/cifar100_set` | `cifar100_set/` |
| facebook--convnext-base-384-22k-1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--convnext-small-224 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--convnext-xlarge-384-22k-1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--convnextv2-base-1k-224 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--convnextv2-huge-22k-384 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--convnextv2-large-22k-384 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--convnextv2-tiny-22k-224 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--convnextv2-tiny-22k-384 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--data2vec-vision-large-ft1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook--levit-128S | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| facebook_convnextv2-huge-22k-512 | `dataset/imagenet-1k` | `imagenet-1k/` |
| facebook_deit-small-patch16-224 | `dataset/imagenet-1k` | `imagenet-1k/` |
| flatmoon102__fruits_and_vegetables_image_classification | `dataset` | `fruit_vegetable/` |
| glazzova__body_complexion | `dataset` | `body_shape_v2/` |
| google--bit-50 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| google--efficientnet-b2 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| google--mobilenet_v2_1.4_224 | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| gtfintechlab__ipomine-yolov8-classifier | `dataset` | `ipo_images_v2/` |
| gxl97714__real-estate-classifier-Gab | `dataset` | `indoor_scene/` |
| hungdang1610__gender | `dataset` | `utkface/` |
| ianpan__mammoscreen | `dataset` | `rsna_breast_subset/` |
| imatag__stable-signature-bzh-detector-resnet18 | `dataset` | `cifake/` |
| jameslahm__lsnet_b | `dataset` | `imagenet_1k_val/` |
| kawaimasa__kawai-aesthetic-scorer-convnextv2 | `dataset` | `anime_aesthetic/` |
| microsoft--beit-base-patch16-384 | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| microsoft--swin-large-patch4-window12-384 | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| microsoft--swinv2-base-patch4-window12-192-22k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| microsoft--swinv2-large-patch4-window12to24-192to384-22kto1k-ft | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| microsoft_resnet-34 | `dataset/imagenet-1k` | `imagenet-1k/` |
| microsoft_swinv2-tiny-patch4-window8-256 | `dataset/imagenet-1k` | `imagenet-1k/` |
| nateraw--vit-base-patch16-224-cifar10 | `dataset/cifar-10-batches-py` | `cifar-10-batches-py/` |
| nickmuchi_vit-finetuned-chest-xray-pneumonia | `dataset/chest-xray-pneumonia/chest_xray/test` | `chest-xray-pneumonia/chest_xray/test/` |
| nvidia--MambaVision-L-1K | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| nvidia--MambaVision-L-21K | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| nvidia--mit-b1 | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| nvidia__MambaVision-L2-512-21K | `dataset` | `imagenet_1k_val/` |
| ongkn__attraction-classifier | `dataset` | `scut_fbp5500/` |
| onnx-community__age-gender-prediction-ONNX | `dataset` | `utkface/` |
| prithivMLmods__AI-vs-Deepfake-vs-Real-v2.0 | `dataset` | `ai_deepfake_real/` |
| prithivMLmods__AIorNot-SigLIP2 | `dataset` | `aiornot/` |
| prithivMLmods__Augmented-Waste-Classifier-SigLIP2 | `dataset` | `waste10/` |
| prithivMLmods__Bird-Species-Classifier-526 | `dataset` | `birds525/` |
| prithivMLmods__Bone-Fracture-Detection | `dataset` | `bone_fracture/` |
| prithivMLmods__Deepfake-Detect-Siglip2 | `dataset` | `deepfake_vs_real/` |
| prithivMLmods__Deepfake-Detection-Exp-02-22 | `dataset` | `deepfake_vs_real/` |
| prithivMLmods__Fashion-Mnist-SigLIP2 | `dataset` | `_fashion_mnist/` |
| prithivMLmods__Mnist-Digits-SigLIP2 | `dataset` | `_mnist/` |
| prithivMLmods__Multilabel-GeoSceneNet | `dataset` | `multilabel_geoscenenet/` |
| prithivMLmods__Trash-Net | `dataset` | `_trashnet/` |
| prithivMLmods__open-scene-detection | `dataset` | `open_scene/` |
| rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224 | `dataset/Human_Action_Recognition` | `Human_Action_Recognition/` |
| strangerguardhf_nsfw-image-detection | `dataset/NSFW-MultiDomain-Classification` | `NSFW-MultiDomain-Classification/` |
| subh71__medical | `dataset` | `chest_ct/` |
| timm--convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384 | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320 | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--convnext_xxlarge.clip_laion2b_soup_ft_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--convnextv2_nano.fcmae_ft_in22k_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--convnextv2_tiny.fcmae_ft_in22k_in1k_384 | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--efficientformer_l1.snap_dist_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--efficientnet_b3.ra2_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--efficientvit_b0.r224_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--eva02_tiny_patch14_336.mim_in22k_ft_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--maxvit_xlarge_tf_512.in21k_ft_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--mobilenetv2_100.ra_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--mobilenetv4_conv_small_050.e3000_r224_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--mobilenetv4_hybrid_large.ix_e600_r384_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--tf_efficientnetv2_m.in21k_ft_in1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| timm--tf_efficientnetv2_xl.in21k_ft_in1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| timm--vit_base_patch16_clip_384.laion2b_ft_in1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| timm--vit_base_patch32_clip_448.laion2b_ft_in12k_in1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| timm--vit_base_patch8_224.augreg2_in21k_ft_in1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| timm--vit_base_r50_s16_384.orig_in21k_ft_in1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| timm--vit_small_patch16_224.augreg_in21k_ft_in1k | `dataset/imagenet-1k-parquet` | `imagenet-1k-parquet/` |
| timm--vit_tiny_patch16_224.augreg_in21k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k | `dataset/ILSVRC___imagenet-1k` | `ILSVRC___imagenet-1k/` |
| timm__inception_v4.tf_in1k | `dataset` | `imagenet_1k_val/` |
| timm__mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k | `dataset` | `imagenet_1k_val/` |
| timm__naflexvit_base_patch16_par_gap.e300_s576_in1k | `dataset` | `imagenet_1k_val/` |
| timm__vit_base_patch16_rope_reg1_gap_256.sbb_in1k | `dataset` | `imagenet_1k_val/` |
| timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k | `dataset` | `imagenet_1k_val/` |
| timm_vit_base_patch16_224.augreg_in21k | `dataset/imagenet-1k` | `imagenet-1k/` |
| touchtech__fashion-images-gender-age | `dataset` | `utkface/` |
| ufal__vit-historical-page | `dataset` | `historical-page-public-sample/` |
| valentinocc__dog-breed-classifier | `dataset` | `stanford_dogs/` |
| varun1505__face-characteristics | `dataset` | `facial_skin_conditions_v2/` |
| whizystems__NSFW-filterization | `dataset` | `decent_scan/` |

## 公共单标签评测

在仓库根目录使用模型环境说明中指定的环境。推理入口负责数据准备、预处理、模型前向、结果转换及 `inference_output.json` 写入。

```bash
model='classification/wangxu/models/<model-name>'
run="$model/result/full_s5000_$(date +%Y%m%d_%H%M%S_%N)"
python -B "$model/inference.py" --output-dir "$run"
python -I -B classification/evaluate.py --run-dir "$run"
```

默认入口首次全量运行使用 `result/run_001/`。该目录已存在时自动分配新的 `full_s5000_*` 目录。指定 `--output-dir` 时使用该目录，路径已存在即报错。公共评分命令使用本次推理打印的目录。

`inference_output.json` 的 `task` 为 `classification`，成功时 `state` 为 `completed`，`bundles` 为相对路径列表。每个单标签评分包包含 `annotations.json`、`predictions.json` 和 `protocol.json`，协议为 `model-eval/score-classification/v1`。评测入口校验输入散列、样本覆盖和预测排列，写入各包的 `metrics.json` 和运行目录的 `evaluation_summary.json`。



<!-- joytag-project-scoring-exception -->
`classification/wangxu/models/fancyfeast_joytag/` 采用项目内专属多标签评分方案。
该项目的 `inference.py` 负责准备、推理、输出转换，并调用
`inference/evaluate_multilabel.py` 完成多标签评分。
这是用户批准的 JoyTag 项目约定，允许该项目使用专属评测模块。
项目仍须维护统一推理入口、权重目录、结果目录、README 和环境映射。

<!-- camie-project-scoring-exception -->
## Camie 多标签评分例外

用户明确批准 `Camais03/camie-tagger`、`Camais03/camie-tagger-v2` 沿用模型内多标签评分方案。
统一 inference.py 负责准备、推理、转换并调用 inference/camie_benchmark.py 的 score_run 评分。
结果格式为 standardized_multilabel/，验收报告 mAP、Micro-F1、Macro-F1、平均前向耗时。
这一例外不宣称公共单标签 classification/evaluate.py 能读取多标签结果；其余单标签模型仍使用公共入口。
两版当前均使用 Danbooru2022 固定分片全部 5,000 张，分别记录完整词表、标签映射、阈值与宏平均范围。


<!-- shared-multilabel-protocol -->
## 公共多标签评测

classification/evaluate.py 同时支持原有单标签协议和 model-eval/score-multilabel/v1。多标签 bundle 含 annotations.json、scores.npy、protocol.json；协议固定类别、样本顺序、标签范围、阈值及文件哈希。mAP 与 Macro-F1 对范围内至少一个正例的标签平均，Micro-F1 对指定的所有标签计算。调用方式与单标签相同：python -I -B classification/evaluate.py --run-dir <运行目录>。具体数据标签缺失、映射及排除范围由模型 protocol.json 记录。


<!-- scalar-regression-protocol -->
## 双任务模型的标量回归评分

公共 evaluate.py 支持 model-eval/score-regression/v1，与现有单标签、多标签协议共用 --run-dir 和 --bundle。标量回归 bundle 包含 annotations.json（samples 中 sample_id/value）、predictions.json（sample_id/prediction）及 protocol.json（输入哈希、单位、完成样本）；输出 MAE 和 RMSE。age-gender-prediction 同次推理生成性别分类及两种年龄回归 bundle，不重跑模型。现有分类评分路径不变。

</details>
