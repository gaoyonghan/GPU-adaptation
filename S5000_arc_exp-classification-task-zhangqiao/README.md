# S5000 图像分类统一推理与评测

在本项目根目录使用 Bash。准备 S5000 的 MUSA 驱动、Docker、MT Container Toolkit、Python 3、所选模型的权重和对应数据集。所有已接入模型共用 [run-s5000.sh](run-s5000.sh)。切换模型时按文末索引修改模型配置名。数据路径传 `auto` 时使用该模型配置的数据集。

## 1. 导入镜像

使用同级 `../zhangqiao/environment/` 中的镜像包及校验文件。已导入 `zhangqiao-classification-s5000-unified:1.0` 时可以跳过。

```bash
IMAGE_DIR="$(pwd -P)/../zhangqiao/environment"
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

## 2. 小样本推理与评测

用 `mthreads-gmi` 查看空闲 GPU，将 `GPU` 改为实际卡号。以下命令按模型配置运行小样本推理，并评测这批预测。也可将 `DATASET` 设为其他机器上的实际数据集目录。

```bash
MODEL=microsoft--resnet-34
DATASET=auto
GPU=6
bash run-s5000.sh "$MODEL" "$DATASET" "$GPU" smoke
```

例如运行 ConvNeXt-small 时，将 `MODEL` 改为 `facebook--convnext-small-224`。脚本默认从模型索引所列的目录加载 `weights/`。权重存放在其他位置时，可在命令前设置 `S5000_WEIGHTS="/实际路径/weights"`。

## 3. 全量推理与评测

```bash
bash run-s5000.sh "$MODEL" "$DATASET" "$GPU" full
```

脚本调用 `run_inference.py` 推理，再调用 `evaluate.py` 评测。每次运行在 `outputs/<模型配置名>/` 下创建独立目录，并打印其路径。模型按索引使用对应数据集及验证划分。

121 个模型均通过框架的原生推理入口执行。框架管理批处理、预测与标注写入、前向计时及统一评测。部分模型复用原目录中的网络定义、权重加载组件、预处理和数据读取组件，保留原有标签映射和验证集划分。

GeoSceneNet 的现有数据集每张图只提供一个评测标签，Top-1 衡量该单标签基准的表现。美学评分模型的 Top-1 是五个美学等级的准确率。ViT Base AugReg 21K 在同一个 `metrics.json` 中分别报告 `global-21843` 和 `restricted-999` 两种口径。MobileCLIP-S0 使用随配方保存的 ImageNet 文本特征，与原来的文本权重校验绑定。

| 输出文件 | 内容 |
| --- | --- |
| `ground_truth.jsonl` | 统一格式的评测标注 |
| `predictions.jsonl` | 每张图像的预测类别和分数 |
| `metrics.json` | Top-1 准确率和实际计分样本数 |
| `predictions.timing.json` | `mean_forward_ms_per_image`，当前后端可测的前向耗时，另记录预热批次数 |

## 接入新模型

1. 在 [模型注册表](registry/model_registry.json) 添加模型条目，并添加对应的 `registry/classification/<模型配置名>/model.json`。
2. 在 `configs/<模型配置名>/` 添加 `inference.json` 和 `evaluation.json`。在推理配置的 `s5000.weights_dir` 填写 `../zhangqiao/models/` 下的模型目录名。在 `s5000.dataset_layout` 中选择 `imagenet1k_csv` 或 `jsonl`。使用 `jsonl` 时，将统一格式的 `ground_truth.jsonl` 放在数据集根目录，推理配置的 `input.image_dir` 指向容器内 `/evaluation-data` 下的实际图像目录。
3. 用本页的 `run-s5000.sh`，传入新模型配置名、数据集路径、空闲 GPU 编号和运行模式。

## 模型索引

数据路径相对于 GPU 适配项目根目录。ImageNet 的目录格式与模型配置对应，共有图像和 CSV、Parquet、Arrow 三种来源。

<details>
<summary>展开 121 个分类模型</summary>

| 模型 | 启动参数 `MODEL` | 数据路径 | 推理实现 |
| --- | --- | --- | --- |
| `aaraki/vit-base-patch16-224-in21k-finetuned-cifar10` | `aaraki_vit-base-patch16-224-in21k-finetuned-cifar10` | `dataset/cifar-10-batches-py` | 框架原生 |
| `amrul-hzz/watermark_detector` | `amrul-hzz--watermark_detector` | `dataset/scenery_watermarks` | 框架原生 |
| `apple/coreml-FastViT-MA36` | `apple_coreml-FastViT-MA36` | `dataset/imagenet-1k` | 框架原生 |
| `apple/mobileclip_s0_timm` | `apple_mobileclip_s0_timm` | `dataset/imagenet-1k` | 框架原生 |
| `apple/mobilevitv2-1.0-imagenet1k-256` | `apple_mobilevitv2-1.0-imagenet1k-256` | `dataset/imagenet-1k` | 框架原生 |
| `ashduino101/furry-species-classification` | `ashduino101__furry-species-classification` | `dataset` | 框架原生 |
| `ashish-001/deepfake-detection-using-ViT` | `ashish-001__deepfake-detection-using-ViT` | `dataset` | 框架原生 |
| `asyafalni/arabichar-v3` | `asyafalni__arabichar-v3` | `dataset` | 框架原生 |
| `Bazaar/cv_solar_panel_defect_detection` | `Bazaar__cv_solar_panel_defect_detection` | `dataset` | 框架原生 |
| `boluobobo/ItsNotAI-ai-detector-v2` | `boluobobo__ItsNotAI-ai-detector-v2` | `dataset` | 框架原生 |
| `capcheck/ai-image-detection` | `capcheck__ai-image-detection` | `dataset` | 框架原生 |
| `cledoux42/GenderNew_v002` | `cledoux42__GenderNew_v002` | `dataset` | 框架原生 |
| `Devarshi/Brain_Tumor_Classification` | `Devarshi--Brain_Tumor_Classification` | `dataset/Brain-Tumor-Classification/Testing` | 框架原生 |
| `Dewa/dog_emotion_v3` | `Dewa__dog_emotion_v3` | `dataset` | 框架原生 |
| `dima806/animal_151_types_image_detection` | `dima806__animal_151_types_image_detection` | `dataset` | 框架原生 |
| `dima806/farm_insects_image_detection` | `dima806__farm_insects_image_detection` | `dataset` | 框架原生 |
| `dima806/smoker_image_classification` | `dima806__smoker_image_classification` | `dataset` | 框架原生 |
| `dima806/vehicle_10_types_image_detection` | `dima806__vehicle_10_types_image_detection` | `dataset` | 框架原生 |
| `dima806/yoga_pose_image_classification` | `dima806__yoga_pose_image_classification` | `dataset` | 框架原生 |
| `dima806/mushrooms_image_detection` | `dima806_mushrooms_image_detection` | `dataset/Mushroom-Species/dataset` | 框架原生 |
| `edadaltocg/resnet18_cifar100` | `edadaltocg--resnet18_cifar100` | `dataset/cifar100_set` | 框架原生 |
| `EdBianchi/vit-fire-detection` | `EdBianchi_vit-fire-detection` | `dataset/SmokeFire` | 框架原生 |
| `facebook/convnext-base-384-22k-1k` | `facebook--convnext-base-384-22k-1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/convnext-small-224` | `facebook--convnext-small-224` | `dataset/imagenet-1k` | 框架原生 |
| `facebook/convnext-xlarge-384-22k-1k` | `facebook--convnext-xlarge-384-22k-1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/convnextv2-base-1k-224` | `facebook--convnextv2-base-1k-224` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/convnextv2-huge-22k-384` | `facebook--convnextv2-huge-22k-384` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/convnextv2-large-22k-384` | `facebook--convnextv2-large-22k-384` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/convnextv2-tiny-22k-224` | `facebook--convnextv2-tiny-22k-224` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/convnextv2-tiny-22k-384` | `facebook--convnextv2-tiny-22k-384` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/data2vec-vision-large-ft1k` | `facebook--data2vec-vision-large-ft1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/levit-128S` | `facebook--levit-128S` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `facebook/convnextv2-huge-22k-512` | `facebook_convnextv2-huge-22k-512` | `dataset/imagenet-1k` | 框架原生 |
| `facebook/deit-small-patch16-224` | `facebook_deit-small-patch16-224` | `dataset/imagenet-1k` | 框架原生 |
| `flatmoon102/fruits_and_vegetables_image_classification` | `flatmoon102__fruits_and_vegetables_image_classification` | `dataset` | 框架原生 |
| `Ganesh-KSV/vit-face-recognition-1` | `Ganesh-KSV__vit-face-recognition-1` | `dataset` | 框架原生 |
| `glazzova/body_complexion` | `glazzova__body_complexion` | `dataset` | 框架原生 |
| `google/bit-50` | `google--bit-50` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `google/efficientnet-b2` | `google--efficientnet-b2` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `google/mobilenet_v2_1.4_224` | `google--mobilenet_v2_1.4_224` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `gtfintechlab/ipomine-yolov8-classifier` | `gtfintechlab__ipomine-yolov8-classifier` | `dataset` | 框架原生 |
| `gxl97714/real-estate-classifier-Gab` | `gxl97714__real-estate-classifier-Gab` | `dataset` | 框架原生 |
| `hungdang1610/gender` | `hungdang1610__gender` | `dataset` | 框架原生 |
| `ianpan/mammoscreen` | `ianpan__mammoscreen` | `dataset` | 框架原生 |
| `Illia56/Illia56-Military-Aircraft-Detection` | `Illia56_Illia56-Military-Aircraft-Detection` | `dataset/Military-Aircraft-Detection` | 框架原生 |
| `imatag/stable-signature-bzh-detector-resnet18` | `imatag__stable-signature-bzh-detector-resnet18` | `dataset` | 框架原生 |
| `InfoBayAI/resnet18-mri-anatomy-classifier` | `InfoBayAI__resnet18-mri-anatomy-classifier` | `dataset` | 框架原生 |
| `jameslahm/lsnet_b` | `jameslahm__lsnet_b` | `dataset` | 框架原生 |
| `JuanMa360/room-classification` | `JuanMa360__room-classification` | `dataset` | 框架原生 |
| `kawaimasa/kawai-aesthetic-scorer-convnextv2` | `kawaimasa__kawai-aesthetic-scorer-convnextv2` | `dataset` | 框架原生 |
| `microsoft/beit-base-patch16-384` | `microsoft--beit-base-patch16-384` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `microsoft/resnet-34` | `microsoft--resnet-34` | `dataset/imagenet-1k` | 框架原生 |
| `microsoft/swin-large-patch4-window12-384` | `microsoft--swin-large-patch4-window12-384` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `microsoft/swinv2-base-patch4-window12-192-22k` | `microsoft--swinv2-base-patch4-window12-192-22k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `microsoft/swinv2-large-patch4-window12to16-192to256-22kto1k-ft` | `microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `microsoft/swinv2-large-patch4-window12to24-192to384-22kto1k-ft` | `microsoft--swinv2-large-patch4-window12to24-192to384-22kto1k-ft` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `microsoft/swinv2-tiny-patch4-window8-256` | `microsoft_swinv2-tiny-patch4-window8-256` | `dataset/imagenet-1k` | 框架原生 |
| `nateraw/vit-base-patch16-224-cifar10` | `nateraw--vit-base-patch16-224-cifar10` | `dataset/cifar-10-batches-py` | 框架原生 |
| `nickmuchi/vit-finetuned-chest-xray-pneumonia` | `nickmuchi_vit-finetuned-chest-xray-pneumonia` | `dataset/chest-xray-pneumonia/chest_xray/test` | 框架原生 |
| `nvidia/MambaVision-L-1K` | `nvidia--MambaVision-L-1K` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `nvidia/MambaVision-L-21K` | `nvidia--MambaVision-L-21K` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `nvidia/mit-b1` | `nvidia--mit-b1` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `nvidia/MambaVision-L2-512-21K` | `nvidia__MambaVision-L2-512-21K` | `dataset` | 框架原生 |
| `ongkn/attraction-classifier` | `ongkn__attraction-classifier` | `dataset` | 框架原生 |
| `onnx-community/age-gender-prediction-ONNX` | `onnx-community__age-gender-prediction-ONNX` | `dataset` | 框架原生 |
| `OSCF/TrapperAI-v02.2024` | `OSCF__TrapperAI-v02.2024` | `dataset` | 框架原生 |
| `Parveshiiii/breast-cancer-detector` | `Parveshiiii__breast-cancer-detector` | `dataset` | 框架原生 |
| `prithivMLmods/AI-vs-Deepfake-vs-Real-v2.0` | `prithivMLmods__AI-vs-Deepfake-vs-Real-v2.0` | `dataset` | 框架原生 |
| `prithivMLmods/AIorNot-SigLIP2` | `prithivMLmods__AIorNot-SigLIP2` | `dataset` | 框架原生 |
| `prithivMLmods/Augmented-Waste-Classifier-SigLIP2` | `prithivMLmods__Augmented-Waste-Classifier-SigLIP2` | `dataset` | 框架原生 |
| `prithivMLmods/Bird-Species-Classifier-526` | `prithivMLmods__Bird-Species-Classifier-526` | `dataset` | 框架原生 |
| `prithivMLmods/Bone-Fracture-Detection` | `prithivMLmods__Bone-Fracture-Detection` | `dataset` | 框架原生 |
| `prithivMLmods/Deepfake-Detect-Siglip2` | `prithivMLmods__Deepfake-Detect-Siglip2` | `dataset` | 框架原生 |
| `prithivMLmods/Deepfake-Detection-Exp-02-22` | `prithivMLmods__Deepfake-Detection-Exp-02-22` | `dataset` | 框架原生 |
| `prithivMLmods/Fashion-Mnist-SigLIP2` | `prithivMLmods__Fashion-Mnist-SigLIP2` | `dataset` | 框架原生 |
| `prithivMLmods/Mnist-Digits-SigLIP2` | `prithivMLmods__Mnist-Digits-SigLIP2` | `dataset` | 框架原生 |
| `prithivMLmods/Multilabel-GeoSceneNet` | `prithivMLmods__Multilabel-GeoSceneNet` | `dataset` | 框架原生 |
| `prithivMLmods/open-scene-detection` | `prithivMLmods__open-scene-detection` | `dataset` | 框架原生 |
| `prithivMLmods/Trash-Net` | `prithivMLmods__Trash-Net` | `dataset` | 框架原生 |
| `RavenOnur/Sign-Language` | `RavenOnur--Sign-Language` | `dataset/Sign_Language_MNIST` | 框架原生 |
| `rvv-karma/Human-Action-Recognition-VIT-Base-patch16-224` | `rvv-karma--Human-Action-Recognition-VIT-Base-patch16-224` | `dataset/Human_Action_Recognition` | 框架原生 |
| `ShimaGh/Brain-Tumor-Detection` | `ShimaGh__Brain-Tumor-Detection` | `dataset` | 框架原生 |
| `SixAILab/nepa-base-patch14-224-sft` | `SixAILab__nepa-base-patch14-224-sft` | `dataset` | 框架原生 |
| `strangerguardhf/nsfw-image-detection` | `strangerguardhf_nsfw-image-detection` | `dataset/NSFW-MultiDomain-Classification` | 框架原生 |
| `subh71/medical` | `subh71__medical` | `dataset` | 框架原生 |
| `Sumsub/Sumsub-ffs-synthetic-1.0_sd_5` | `Sumsub__Sumsub-ffs-synthetic-1.0_sd_5` | `dataset` | 框架原生 |
| `timm/convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384` | `timm--convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320` | `timm--convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/convnext_xxlarge.clip_laion2b_soup_ft_in1k` | `timm--convnext_xxlarge.clip_laion2b_soup_ft_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/convnextv2_nano.fcmae_ft_in22k_in1k` | `timm--convnextv2_nano.fcmae_ft_in22k_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/convnextv2_tiny.fcmae_ft_in22k_in1k_384` | `timm--convnextv2_tiny.fcmae_ft_in22k_in1k_384` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/efficientformer_l1.snap_dist_in1k` | `timm--efficientformer_l1.snap_dist_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/efficientnet_b3.ra2_in1k` | `timm--efficientnet_b3.ra2_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/efficientvit_b0.r224_in1k` | `timm--efficientvit_b0.r224_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | `timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` | `timm--eva02_tiny_patch14_336.mim_in22k_ft_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/maxvit_xlarge_tf_512.in21k_ft_in1k` | `timm--maxvit_xlarge_tf_512.in21k_ft_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/mobilenetv2_100.ra_in1k` | `timm--mobilenetv2_100.ra_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/mobilenetv4_conv_small_050.e3000_r224_in1k` | `timm--mobilenetv4_conv_small_050.e3000_r224_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/mobilenetv4_hybrid_large.ix_e600_r384_in1k` | `timm--mobilenetv4_hybrid_large.ix_e600_r384_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/tf_efficientnetv2_m.in21k_ft_in1k` | `timm--tf_efficientnetv2_m.in21k_ft_in1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `timm/tf_efficientnetv2_xl.in21k_ft_in1k` | `timm--tf_efficientnetv2_xl.in21k_ft_in1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `timm/vit_base_patch16_clip_384.laion2b_ft_in1k` | `timm--vit_base_patch16_clip_384.laion2b_ft_in1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `timm/vit_base_patch32_clip_448.laion2b_ft_in12k_in1k` | `timm--vit_base_patch32_clip_448.laion2b_ft_in12k_in1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `timm/vit_base_patch8_224.augreg2_in21k_ft_in1k` | `timm--vit_base_patch8_224.augreg2_in21k_ft_in1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `timm/vit_base_r50_s16_384.orig_in21k_ft_in1k` | `timm--vit_base_r50_s16_384.orig_in21k_ft_in1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` | `timm--vit_small_patch16_224.augreg_in21k_ft_in1k` | `dataset/imagenet-1k-parquet` | 框架原生 |
| `timm/vit_tiny_patch16_224.augreg_in21k` | `timm--vit_tiny_patch16_224.augreg_in21k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k` | `timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k` | `dataset/ILSVRC___imagenet-1k` | 框架原生 |
| `timm/inception_v4.tf_in1k` | `timm__inception_v4.tf_in1k` | `dataset` | 框架原生 |
| `timm/mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k` | `timm__mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k` | `dataset` | 框架原生 |
| `timm/naflexvit_base_patch16_par_gap.e300_s576_in1k` | `timm__naflexvit_base_patch16_par_gap.e300_s576_in1k` | `dataset` | 框架原生 |
| `timm/vit_base_patch16_rope_reg1_gap_256.sbb_in1k` | `timm__vit_base_patch16_rope_reg1_gap_256.sbb_in1k` | `dataset` | 框架原生 |
| `timm/vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k` | `timm__vit_mediumd_patch16_reg4_gap_384.sbb2_e200_in12k_ft_in1k` | `dataset` | 框架原生 |
| `timm/vit_base_patch16_224.augreg_in21k` | `timm_vit_base_patch16_224.augreg_in21k` | `dataset/imagenet-1k` | 框架原生 |
| `touchtech/fashion-images-gender-age` | `touchtech__fashion-images-gender-age` | `dataset` | 框架原生 |
| `ufal/vit-historical-page` | `ufal__vit-historical-page` | `dataset` | 框架原生 |
| `valentinocc/dog-breed-classifier` | `valentinocc__dog-breed-classifier` | `dataset` | 框架原生 |
| `varun1505/face-characteristics` | `varun1505__face-characteristics` | `dataset` | 框架原生 |
| `Vishaltiwari2019/food_classifier_one` | `Vishaltiwari2019__food_classifier_one` | `dataset` | 框架原生 |
| `whizystems/NSFW-filterization` | `whizystems__NSFW-filterization` | `dataset` | 框架原生 |

</details>
