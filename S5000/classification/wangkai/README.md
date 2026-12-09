# WK 模型统一运行说明（S5000）

参照 classification/zhangqiao/README.md 编写。统一镜像、单卡执行、先小样本后全量。当前目录共有 72 个模型，2026-12-09 小样本核查中 69 个直接通过、SuSy 补充依赖后通过，另 2 个阻塞。本文命令适用于已通过的 70 个入口；不能凭 README 解决缺失真实权重或 NATTEN 后端。

## 1. 准备与导入镜像

在 Bash 中执行。需要保留 models 下的原生 inference 代码、weights、environment 下所有模型专属依赖和共享 dataset。启动器保留原脚本的路径别名，并把本次结果单独挂载到模型 result 的新目录，避免覆盖原结果。

```bash
cd "/mnt/data/model inference for GPU adaptation"
PROJECT="$(pwd -P)"
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then DOCKER=(sudo docker); fi
IMAGE_DIR="$PROJECT/classification/zhangqiao/environment"
(cd "$IMAGE_DIR" && sha256sum -c s5000-classification-unified-1.0.tar.gz.sha256 && "${DOCKER[@]}" image load -i s5000-classification-unified-1.0.tar.gz)
```

已导入 zhangqiao-classification-s5000-unified:1.0 时可跳过校验导入。Docker 需具备 mthreads runtime，当前用户需要 docker 权限或 sudo docker 权限。

从 GitHub 部署时，将本目录放到项目根目录下的 `classification/wk/`，按各模型的权重说明准备 `weights/`，并按环境说明补齐模型依赖。

## 2. 小样本推理

```bash
mthreads-gmi
MODEL=yolov8m-scene-classification
GPU=7
bash "$PROJECT/classification/wk/run-s5000.sh" "$MODEL" "$GPU" smoke
```

将 MODEL 改为文末任一可运行目录名。默认最多 32 张真实样本；batch=4，AIM-7B batch=1，数据加载 workers=0；精度沿用模型入口默认值。单个模型只暴露一张 GPU。数据路径由原入口默认配置读取，无需逐模型手填。

## 3. 全量推理与评测

```bash
bash "$PROJECT/classification/wk/run-s5000.sh" "$MODEL" "$GPU" full
```

full 移除样本数量限制，其他配置与 smoke 一致。本轮只验证了小样本，未重新验证 70 个模型的全量运行。大数据集执行时间、显存需求及标签范围见各模型 README。

## 4. 结果与评分

每次输出在 models/<模型>/result/unified_<smoke或full>_<时间>/ 下。launcher.log 保存完整容器输出，launcher.json 保存命令和物理 GPU，launcher_status.json 保存退出码。模型自身通常会在其下再生成本次运行子目录；具体路径由日志中的 Results 或 run_dir 指出。

原入口已接入公共 classification/evaluate.py 的模型会自动生成 evaluation_summary.json。其余原入口可能使用专属评分，不能统一宣称全部遵循公共分类协议；分割任务沿用其专属分割评测。公共协议结果可在相同镜像和项目挂载条件下用 python -I -B /workspace/classification/evaluate.py --run-dir <容器内本次运行目录> 重评。

小样本通过仅表示当前样本入口可执行，不保证全量完成、高精度或无训练集重叠。

## 5. 依赖与阻塞

- SuSy 额外依赖固定保存在 environment/unified-extra，启动器自动加入 PYTHONPATH。其版本为 scikit-image 0.24.0、lazy-loader 0.4、imageio 2.37.0、tifffile 2025.5.10。迁移时必须保留此目录。
- shi-labs__oneformer_ade20k_dinat_large：缺少 NATTEN 邻域注意力后端；需适配 S5000/MUSA 后复测，目前启动器明确拒绝执行。
- food-recognition-model：121 字节 classification_model.h5 是占位文本；需要真实训练权重、模型和标签顺序，目前启动器明确拒绝执行。

## 6. 全目录索引

| 模型目录 | 小样本状态 | 数据入口/结果说明 |
|---|---|---|
| AIM-600M | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| AIM-7B | 通过 | 项目根目录 / 'dataset' / 'imagenet-1k' / 'val' |
| AIorNot | 通过 | 项目根目录 / 'dataset/CIFAKE' |
| CommunityForensics-DeepfakeDet-ViT | 通过 | 项目根目录 / 'dataset/CIFAKE' |
| FacialEmoRecog | 通过 | 项目根目录 / 'dataset/FER2013/fer2013.csv' |
| Food-101-93M | 通过 | 项目根目录 / 'dataset/Food-101' |
| MambaVision-B-1K | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| MambaVision-L2-1K | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| SuSy | 通过（需额外依赖） | 项目根目录 / 'dataset/synthbuster_eval/synthbuster.zip' |
| VIT | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| ViT_Deepfake_Detection | 通过 | 项目根目录 / 'dataset/140k-real-and-fake-faces/data' |
| age-gender-prediction | 通过 | 项目根目录 / 'dataset/utkface' |
| ai-image-detector-deploy | 通过 | 项目根目录 / 'dataset/CIFAKE' |
| ai_vs_real_image_detection | 通过 | 项目根目录 / 'dataset/CIFAKE' |
| beit-base-finetuned-ade-640-640 | 通过 | 见模型 README（原入口固定数据） |
| beit-large-finetuned-ade-640-640 | 通过 | 项目根目录 / 'dataset/ADE20K' |
| beit-large-patch16-512 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| bird-species-classifier | 通过 | 项目根目录 / 'dataset/bird-species-dataset' |
| clip-ViT-B-32-vision | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| coreml-FastViT-T8 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| cvt-13 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| deit-base-patch16-224 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| deit-tiny-patch16-224 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| dinov2-base-finetuned-SkinDisease | 通过 | 项目根目录 / 'dataset/ISIC2018' |
| eva02_large_patch14_448.mim_m38m_ft_in1k | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| eva02_large_patch14_448.mim_m38m_ft_in22k_in1k | 通过 | 项目根目录 / 'dataset' / 'imagenet-1k' / 'val' |
| eva02_large_patch14_clip_336.merged2b_ft_inat21 | 通过 | 项目根目录 / 'dataset/bioclip_meta_album/plantnet' |
| facial_age_image_detection | 通过 | 项目根目录 / 'dataset/utkface' |
| food-recognition-model | 阻塞 | 见模型 README（原入口固定数据） |
| man_woman_face_image_detection | 通过 | 项目根目录 / 'dataset/FairFace' |
| mattmdjaga__segformer_b2_clothes | 通过 | 见模型 README（原入口固定数据） |
| mit-b5 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| mobilevit-xx-small | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| nsfw-image-detection | 通过 | 项目根目录 / 'dataset/NSFW-MultiDomain-Classification' |
| nsfwfilter | 通过 | 项目根目录 / 'dataset/NSFW-MultiDomain-Classification' |
| nvidia__segformer-b0-finetuned-ade-512-512 | 通过 | 见模型 README（原入口固定数据） |
| nvidia__segformer-b0-finetuned-cityscapes-1024-1024 | 通过 | 见模型 README（原入口固定数据） |
| nvidia__segformer-b1-finetuned-ade-512-512 | 通过 | 见模型 README（原入口固定数据） |
| nvidia__segformer-b1-finetuned-cityscapes-1024-1024 | 通过 | 见模型 README（原入口固定数据） |
| nvidia__segformer-b3-finetuned-ade-512-512 | 通过 | 见模型 README（原入口固定数据） |
| nvidia__segformer-b5-finetuned-ade-640-640 | 通过 | 见模型 README（原入口固定数据） |
| nvidia__segformer-b5-finetuned-cityscapes-1024-1024 | 通过 | 见模型 README（原入口固定数据） |
| onnx-community__BEN2-ONNX | 通过 | 见模型 README（原入口固定数据） |
| onnx-community__BiRefNet-ONNX | 通过 | 见模型 README（原入口固定数据） |
| onnx-community__BiRefNet_lite-ONNX | 通过 | 见模型 README（原入口固定数据） |
| openmmlab__upernet-convnext-small | 通过 | 见模型 README（原入口固定数据） |
| pedestrian_gender_recognition | 通过 | 项目根目录 / 'dataset/FairFace/val.pt' |
| pokemon_classifier | 通过 | 项目根目录 / 'dataset/pokemon-classification-gen1-9' |
| real-estate-image-classification | 通过 | 项目根目录 / 'dataset/MIT-Indoor67' |
| resnet-101 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| resnet-152 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| resnet18.a1_in1k | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| roomclassifier | 通过 | 项目根目录 / 'dataset/house-rooms/House_Room_Dataset' |
| sayeed99__segformer-b2-fashion | 通过 | 见模型 README（原入口固定数据） |
| sayeed99__segformer-b3-fashion | 通过 | 见模型 README（原入口固定数据） |
| sayeed99__segformer_b3_clothes | 通过 | 见模型 README（原入口固定数据） |
| shi-labs__oneformer_ade20k_dinat_large | 阻塞 | 见模型 README（原入口固定数据） |
| shi-labs__oneformer_ade20k_swin_large | 通过 | 见模型 README（原入口固定数据） |
| shi-labs__oneformer_ade20k_swin_tiny | 通过 | 见模型 README（原入口固定数据） |
| siglip2-x256-explicit-content | 通过 | 项目根目录 / 'dataset/NSFW-MultiDomain-Classification' |
| skytnt__anime-seg | 通过 | 见模型 README（原入口固定数据） |
| swin-base-patch4-window7-224 | 通过 | 见模型 README（原入口固定数据） |
| swin-base-patch4-window7-224-in22k | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| swinv2-tiny-patch4-window16-256 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| tue-mps__coco_panoptic_eomt_large_640 | 通过 | 见模型 README（原入口固定数据） |
| vit-base-beans | 通过 | 项目根目录 / 'dataset/beans' |
| vit-base-patch16-224-hentai | 通过 | 项目根目录 / 'dataset/NSFW-MultiDomain-Classification' |
| vit-large-patch32-384 | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| vit_base_patch16_224.augreg2_in21k_ft_in1k | 通过 | 项目根目录 / 'dataset/imagenet-1k/val' |
| wanglab__MedSAM2 | 通过 | 见模型 README（原入口固定数据） |
| wd-swinv2-tagger-v3-hf | 通过 | 项目根目录 / 'dataset/danbooru2022/data/data-0001.zip' |
| yolov8m-scene-classification | 通过 | 项目根目录 / 'dataset/indoor_scene' |

## 新启动器验证

2026-12-09 按本文命令复跑 yolov8m-scene-classification 和 SuSy，均完成 32 张样本推理及公共评分，启动器退出码均为 0。其余 68 个可运行入口的配置来自上一轮逐模型小样本实测命令，本轮未再次全部执行。
