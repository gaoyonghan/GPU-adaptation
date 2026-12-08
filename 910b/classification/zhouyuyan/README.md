# zhouyuyan · 昇腾 910B 分类模型

本页收录 45 个昇腾 910B 分类模型。各模型页提供运行步骤、数据协议和历史结果；新环境的可用性以环境自检和实际运行结果为准。

[分类任务](../README.md) · [环境说明](environment/README.md) · [模型环境映射](environment/model_environment.csv)

各模型 README 按“填写路径 → 激活已有环境 → 推理 → 评分 → 验收”组织。整体更换挂载位置只需修改 `PROJECT_ROOT`，不需要逐条修改命令中的路径。模型间的脚本参数、样本范围和评分协议有差异，请使用各自的命令。

当前代码仍有两类阻塞：10 个 ImageNet 入口缺少 `environment/bootstrap.py`，其余 35 个入口的评分器哈希与现有任务评分器不一致。各模型页列出对应问题，运行前须先解决。

| 模型 | 使用环境 | 评分入口 |
| --- | --- | --- |
| [HPAI-BSC_SuSy](models/HPAI-BSC_SuSy/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [Hrishikesh332_autotrain-meme-classification-42897109437](models/Hrishikesh332_autotrain-meme-classification-42897109437/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [IrshadG_Clothes_Classification_hnm_1](models/IrshadG_Clothes_Classification_hnm_1/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [Jayanth2002_dinov2-base-finetuned-SkinDisease](models/Jayanth2002_dinov2-base-finetuned-SkinDisease/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [NTQAI_pedestrian_gender_recognition](models/NTQAI_pedestrian_gender_recognition/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [Nahrawy_AIorNot](models/Nahrawy_AIorNot/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [Rajaram1996_FacialEmoRecog](models/Rajaram1996_FacialEmoRecog/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [WinKawaks_vit-small-patch16-224](models/WinKawaks_vit-small-patch16-224/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [Wvolf_ViT_Deepfake_Detection](models/Wvolf_ViT_Deepfake_Detection/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [aaraki_vit-base-patch16-224-in21k-finetuned-cifar10](models/aaraki_vit-base-patch16-224-in21k-finetuned-cifar10/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [abhilash88_age-gender-prediction](models/abhilash88_age-gender-prediction/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [andupets_real-estate-image-classification](models/andupets_real-estate-image-classification/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [apple_AIM-600M](models/apple_AIM-600M/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [apple_AIM-7B](models/apple_AIM-7B/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [apple_mobilevit-xx-small](models/apple_mobilevit-xx-small/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [buildborderless_CommunityForensics-DeepfakeDet-ViT](models/buildborderless_CommunityForensics-DeepfakeDet-ViT/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [chriamue_bird-species-classifier](models/chriamue_bird-species-classifier/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [cledoux42_Ethnicity_Test_v003](models/cledoux42_Ethnicity_Test_v003/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [dennisjooo_Birds-Classifier-EfficientNetB2](models/dennisjooo_Birds-Classifier-EfficientNetB2/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [dima806_ai_vs_real_image_detection](models/dima806_ai_vs_real_image_detection/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [dima806_facial_age_image_detection](models/dima806_facial_age_image_detection/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [dima806_man_woman_face_image_detection](models/dima806_man_woman_face_image_detection/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [dima806_skin_types_image_detection](models/dima806_skin_types_image_detection/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [facebook_convnext-tiny-224](models/facebook_convnext-tiny-224/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [facebook_deit-base-patch16-224](models/facebook_deit-base-patch16-224/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [facebook_deit-tiny-patch16-224](models/facebook_deit-tiny-patch16-224/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [haywoodsloan_ai-image-detector-deploy](models/haywoodsloan_ai-image-detector-deploy/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [imfarzanansari_skintelligent-acne](models/imfarzanansari_skintelligent-acne/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [imjeffhi_pokemon_classifier](models/imjeffhi_pokemon_classifier/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [keremberke_yolov8m-scene-classification](models/keremberke_yolov8m-scene-classification/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [lazyturtl_roomclassifier](models/lazyturtl_roomclassifier/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [microsoft_cvt-13](models/microsoft_cvt-13/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [microsoft_swin-base-patch4-window7-224-in22k](models/microsoft_swin-base-patch4-window7-224-in22k/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [microsoft_swinv2-tiny-patch4-window16-256](models/microsoft_swinv2-tiny-patch4-window16-256/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [microsoft_swinv2-tiny-patch4-window8-256](models/microsoft_swinv2-tiny-patch4-window8-256/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [nateraw_vit-base-beans](models/nateraw_vit-base-beans/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [nateraw_vit-base-patch16-224-cifar10](models/nateraw_vit-base-patch16-224-cifar10/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [nvidia_mit-b5](models/nvidia_mit-b5/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [prithivMLmods_Food-101-93M](models/prithivMLmods_Food-101-93M/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [timm_eva02_large_patch14_448.mim_m38m_ft_in1k](models/timm_eva02_large_patch14_448.mim_m38m_ft_in1k/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [timm_eva02_large_patch14_448.mim_m38m_ft_in22k_in1k](models/timm_eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [timm_eva02_large_patch14_clip_336.merged2b_ft_inat21](models/timm_eva02_large_patch14_clip_336.merged2b_ft_inat21/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [timm_resnet18.a1_in1k](models/timm_resnet18.a1_in1k/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [timm_vit_base_patch16_224.augreg2_in21k_ft_in1k](models/timm_vit_base_patch16_224.augreg2_in21k_ft_in1k/README.md) | `zhouyuyan-910b` | `evaluate.py` |
| [tonyassi_fashion-clothing-decade](models/tonyassi_fashion-clothing-decade/README.md) | `zhouyuyan-910b` | `evaluate.py` |
