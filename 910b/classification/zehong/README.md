# zehong · 昇腾 910B 分类模型

本页收录 77 个昇腾 910B 分类模型。各模型页提供运行步骤、数据协议和历史结果；新环境的可用性以环境自检和实际运行结果为准。

[分类任务](../README.md) · [环境说明](environment/README.md) · [模型环境映射](environment/model_environment.csv)

各模型 README 按“填写路径 → 激活已有环境 → 推理 → 评分 → 验收”组织。整体更换挂载位置只需修改 `PROJECT_ROOT`，不需要逐条修改命令中的路径。模型间的脚本参数、样本范围和评分协议有差异，请使用各自的命令。

SPIDER-skin、SPIDER-thorax 需要单独准备各模型页指定的数据目录。两个 CheXpert 模型使用各自的专用评分器。

| 模型 | 使用环境 | 评分入口 |
| --- | --- | --- |
| [DunnBC22--vit-base-patch16-224-in21k_vegetables_clf](models/DunnBC22--vit-base-patch16-224-in21k_vegetables_clf/README.md) | `npu-m07-classification` | `evaluate.py` |
| [ProjectPersonal--GenderClassifier](models/ProjectPersonal--GenderClassifier/README.md) | `npu-m07-classification` | `evaluate.py` |
| [SeyedAli--Remote-Sensing-UAV-image-classification](models/SeyedAli--Remote-Sensing-UAV-image-classification/README.md) | `npu-m07-classification` | `evaluate.py` |
| [Sumsub--Sumsub-ffs-synthetic-1.0_mj_5](models/Sumsub--Sumsub-ffs-synthetic-1.0_mj_5/README.md) | `npu-m07-classification` | `evaluate.py` |
| [Sumsub--Sumsub-ffs-synthetic-1.0_sd_200](models/Sumsub--Sumsub-ffs-synthetic-1.0_sd_200/README.md) | `npu-m07-classification` | `evaluate.py` |
| [aspis--swin-finetuned-food101](models/aspis--swin-finetuned-food101/README.md) | `npu-m07-classification` | `evaluate.py` |
| [codewithdark--vit-chest-xray](models/codewithdark--vit-chest-xray/README.md) | `npu-m07-classification` | `evaluate_multilabel.py` |
| [dima806--bird_species_image_detection](models/dima806--bird_species_image_detection/README.md) | `npu-m07-classification` | `evaluate.py` |
| [dima806--chest_xray_pneumonia_detection](models/dima806--chest_xray_pneumonia_detection/README.md) | `npu-m07-classification` | `evaluate.py` |
| [dima806--clothes_image_detection](models/dima806--clothes_image_detection/README.md) | `npu-m07-classification` | `evaluate.py` |
| [dima806--face_obstruction_image_detection](models/dima806--face_obstruction_image_detection/README.md) | `npu-m07-classification` | `evaluate.py` |
| [dima806--fairface_gender_image_detection](models/dima806--fairface_gender_image_detection/README.md) | `npu-m07-classification` | `evaluate.py` |
| [dima806--fruit_100_types_image_detection](models/dima806--fruit_100_types_image_detection/README.md) | `npu-m07-classification` | `evaluate.py` |
| [dima806--hair_type_image_detection](models/dima806--hair_type_image_detection/README.md) | `npu-m07-classification` | `evaluate.py` |
| [edadaltocg--resnet18_cifar100](models/edadaltocg--resnet18_cifar100/README.md) | `npu-m07-classification` | `evaluate.py` |
| [eslamxm--vit-base-food101](models/eslamxm--vit-base-food101/README.md) | `npu-m07-classification` | `evaluate.py` |
| [espejelomar--fastai-pet-breeds-classification](models/espejelomar--fastai-pet-breeds-classification/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnext-base-384-22k-1k](models/facebook--convnext-base-384-22k-1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnext-small-224](models/facebook--convnext-small-224/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnext-xlarge-384-22k-1k](models/facebook--convnext-xlarge-384-22k-1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnextv2-base-1k-224](models/facebook--convnextv2-base-1k-224/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnextv2-huge-22k-384](models/facebook--convnextv2-huge-22k-384/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnextv2-large-22k-384](models/facebook--convnextv2-large-22k-384/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnextv2-tiny-22k-224](models/facebook--convnextv2-tiny-22k-224/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--convnextv2-tiny-22k-384](models/facebook--convnextv2-tiny-22k-384/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--data2vec-vision-large-ft1k](models/facebook--data2vec-vision-large-ft1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [facebook--levit-128S](models/facebook--levit-128S/README.md) | `npu-m07-classification` | `evaluate.py` |
| [gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease](models/gianlab--swin-tiny-patch4-window7-224-finetuned-plantdisease/README.md) | `npu-m07-classification` | `evaluate.py` |
| [google--bit-50](models/google--bit-50/README.md) | `npu-m07-classification` | `evaluate.py` |
| [google--efficientnet-b2](models/google--efficientnet-b2/README.md) | `npu-m07-classification` | `evaluate.py` |
| [google--mobilenet_v2_1.4_224](models/google--mobilenet_v2_1.4_224/README.md) | `npu-m07-classification` | `evaluate.py` |
| [histai--SPIDER-breast-model](models/histai--SPIDER-breast-model/README.md) | `npu-m07-classification` | `evaluate.py` |
| [histai--SPIDER-skin-model](models/histai--SPIDER-skin-model/README.md) | `npu-m07-classification` | `evaluate.py` |
| [histai--SPIDER-thorax-model](models/histai--SPIDER-thorax-model/README.md) | `npu-m07-classification` | `evaluate.py` |
| [itsomk--chexpert-densenet121](models/itsomk--chexpert-densenet121/README.md) | `npu-m07-classification` | `evaluate_chexpert_auroc.py` |
| [jazzmacedo--fruits-and-vegetables-detector-36](models/jazzmacedo--fruits-and-vegetables-detector-36/README.md) | `npu-m07-classification` | `evaluate.py` |
| [keremberke--yolov8m-chest-xray-classification](models/keremberke--yolov8m-chest-xray-classification/README.md) | `npu-m07-classification` | `evaluate.py` |
| [microsoft--beit-base-patch16-384](models/microsoft--beit-base-patch16-384/README.md) | `npu-m07-classification` | `evaluate.py` |
| [microsoft--swin-large-patch4-window12-384](models/microsoft--swin-large-patch4-window12-384/README.md) | `npu-m07-classification` | `evaluate.py` |
| [microsoft--swinv2-base-patch4-window12-192-22k](models/microsoft--swinv2-base-patch4-window12-192-22k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft](models/microsoft--swinv2-large-patch4-window12to16-192to256-22kto1k-ft/README.md) | `npu-m07-classification` | `evaluate.py` |
| [microsoft--swinv2-large-patch4-window12to24-192to384-22kto1k-ft](models/microsoft--swinv2-large-patch4-window12to24-192to384-22kto1k-ft/README.md) | `npu-m07-classification` | `evaluate.py` |
| [mobiuslabsgmbh--CLIP-ViT-H-14-laion2B-2bit_g16_s128-HQQ](models/mobiuslabsgmbh--CLIP-ViT-H-14-laion2B-2bit_g16_s128-HQQ/README.md) | `npu-m07-classification` | `evaluate.py` |
| [nateraw--vit-base-food101](models/nateraw--vit-base-food101/README.md) | `npu-m07-classification` | `evaluate.py` |
| [naver-ai--rdnet_tiny.nv_in1k](models/naver-ai--rdnet_tiny.nv_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [nickmuchi--vit-base-xray-pneumonia](models/nickmuchi--vit-base-xray-pneumonia/README.md) | `npu-m07-classification` | `evaluate.py` |
| [nvidia--MambaVision-L-1K](models/nvidia--MambaVision-L-1K/README.md) | `npu-m07-classification` | `evaluate.py` |
| [nvidia--MambaVision-L-21K](models/nvidia--MambaVision-L-21K/README.md) | `npu-m07-classification` | `evaluate.py` |
| [nvidia--mit-b1](models/nvidia--mit-b1/README.md) | `npu-m07-classification` | `evaluate.py` |
| [prithivMLmods--Age-Classification-SigLIP2](models/prithivMLmods--Age-Classification-SigLIP2/README.md) | `npu-m07-classification` | `evaluate.py` |
| [prithivMLmods--Fire-Detection-Siglip2](models/prithivMLmods--Fire-Detection-Siglip2/README.md) | `npu-m07-classification` | `evaluate.py` |
| [syntheticbot--clip-face-expression](models/syntheticbot--clip-face-expression/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384](models/timm--convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320](models/timm--convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_320/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--convnext_xxlarge.clip_laion2b_soup_ft_in1k](models/timm--convnext_xxlarge.clip_laion2b_soup_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--convnextv2_nano.fcmae_ft_in22k_in1k](models/timm--convnextv2_nano.fcmae_ft_in22k_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--convnextv2_tiny.fcmae_ft_in22k_in1k_384](models/timm--convnextv2_tiny.fcmae_ft_in22k_in1k_384/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--efficientformer_l1.snap_dist_in1k](models/timm--efficientformer_l1.snap_dist_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--efficientnet_b3.ra2_in1k](models/timm--efficientnet_b3.ra2_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--efficientvit_b0.r224_in1k](models/timm--efficientvit_b0.r224_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k](models/timm--eva02_base_patch14_448.mim_in22k_ft_in22k_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--eva02_tiny_patch14_336.mim_in22k_ft_in1k](models/timm--eva02_tiny_patch14_336.mim_in22k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--maxvit_xlarge_tf_512.in21k_ft_in1k](models/timm--maxvit_xlarge_tf_512.in21k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--mobilenetv2_100.ra_in1k](models/timm--mobilenetv2_100.ra_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--mobilenetv4_conv_small_050.e3000_r224_in1k](models/timm--mobilenetv4_conv_small_050.e3000_r224_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--mobilenetv4_hybrid_large.ix_e600_r384_in1k](models/timm--mobilenetv4_hybrid_large.ix_e600_r384_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--tf_efficientnetv2_m.in21k_ft_in1k](models/timm--tf_efficientnetv2_m.in21k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--tf_efficientnetv2_xl.in21k_ft_in1k](models/timm--tf_efficientnetv2_xl.in21k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_base_patch16_clip_384.laion2b_ft_in12k_in1k](models/timm--vit_base_patch16_clip_384.laion2b_ft_in12k_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_base_patch16_clip_384.laion2b_ft_in1k](models/timm--vit_base_patch16_clip_384.laion2b_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_base_patch32_clip_448.laion2b_ft_in12k_in1k](models/timm--vit_base_patch32_clip_448.laion2b_ft_in12k_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_base_patch8_224.augreg2_in21k_ft_in1k](models/timm--vit_base_patch8_224.augreg2_in21k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_base_r50_s16_384.orig_in21k_ft_in1k](models/timm--vit_base_r50_s16_384.orig_in21k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_small_patch16_224.augreg_in21k_ft_in1k](models/timm--vit_small_patch16_224.augreg_in21k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_tiny_patch16_224.augreg_in21k](models/timm--vit_tiny_patch16_224.augreg_in21k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k](models/timm--vit_tiny_patch16_224.augreg_in21k_ft_in1k/README.md) | `npu-m07-classification` | `evaluate.py` |
| [wargoninnovation--wargon-clothing-classifier](models/wargoninnovation--wargon-clothing-classifier/README.md) | `npu-m07-classification` | `evaluate.py` |
