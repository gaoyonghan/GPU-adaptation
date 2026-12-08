# 分割模型索引 · 昇腾 910B

本目录提供 70 个模型的单模型推理、评测包导出和评分流程。评测数据集中位于项目的 `dataset/segmentation/`，权重和结果位于模型目录。

[分割任务](../README.md) · [环境说明](environment/README.md) · [模型环境映射](environment/model_environment.csv)

选择模型后，按其 README 填写路径、激活对应环境、运行单样本检查，再进行全量推理与评分。已有环境可直接复用；可选安装和 OM 资产准备步骤保留在各模型页。

| 模型 | 评测数据与划分 | 精度 | 已有环境 |
| --- | --- | --- | --- |
| [CIDAS__clipseg-rd64-refined](Model/CIDAS__clipseg-rd64-refined/README.md) | PhraseCut `val`，19,495 图文查询 | `fp32` | `seg-pytorch-npu` |
| [ChongCong__Medical-SAM3](Model/ChongCong__Medical-SAM3/README.md) | CVC-ClinicDB `test`，61 图像；CHASE_DB1 `test`，8 图像 | `bf16` | `seg-pytorch-npu` |
| [Intel__dpt-large-ade](Model/Intel__dpt-large-ade/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [Narsil__pet-segmentation](Model/Narsil__pet-segmentation/README.md) | Oxford-IIIT-Pet `test`，3,669 图像 | `fp32` | `seg-keras-cpu` |
| [OBA-Research__vaas](Model/OBA-Research__vaas/README.md) | CASIA2 `full_public_evaluation_corpus`，12,614 图像；DF2023 `seed42_train_holdout_10000`，10,000 图像 | `fp32` | `seg-pytorch-npu` |
| [PramaLLC__BEN](Model/PramaLLC__BEN/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-pytorch-npu` |
| [PramaLLC__BEN2](Model/PramaLLC__BEN2/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-pytorch-npu` |
| [Roboflow__rf-detr-segmentation](Model/Roboflow__rf-detr-segmentation/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-qiuchuangxin-candidate` |
| [SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net](Model/SerdarHelli__Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net/README.md) | Teeth `author_fixed_holdout`，11 图像 | `fp32` | `seg-keras-cpu` |
| [Thalirajesh__Aerial-Drone-Image-Segmentation](Model/Thalirajesh__Aerial-Drone-Image-Segmentation/README.md) | SemanticDrone `public_holdout_seed42`，80 图像 | `fp32` | `seg-pytorch-npu` |
| [Ultralytics_yolov8n_seg](Model/Ultralytics_yolov8n_seg/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-yolo-npu` |
| [Xenova__modnet](Model/Xenova__modnet/README.md) | PPM-100 `public_eval_100`，100 图像 | `fp32` | `seg-keras-cpu` |
| [ZhengPeng7__BiRefNet](Model/ZhengPeng7__BiRefNet/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-pytorch-npu` |
| [ZhengPeng7__BiRefNet-matting](Model/ZhengPeng7__BiRefNet-matting/README.md) | P3M-10k `P3M-500-NP`，500 图像 | `fp32` | `seg-pytorch-npu` |
| [ZhengPeng7__BiRefNet-portrait](Model/ZhengPeng7__BiRefNet-portrait/README.md) | P3M-10k `P3M-500-P`，500 图像 | `fp32` | `seg-pytorch-npu` |
| [ZhengPeng7__BiRefNet_HR](Model/ZhengPeng7__BiRefNet_HR/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-pytorch-npu` |
| [ZhengPeng7__BiRefNet_HR-matting](Model/ZhengPeng7__BiRefNet_HR-matting/README.md) | P3M-10k `P3M-500-NP`，500 图像 | `fp32` | `seg-pytorch-npu` |
| [ZhengPeng7__BiRefNet_lite](Model/ZhengPeng7__BiRefNet_lite/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-pytorch-npu` |
| [ayoubkirouane__Breast-Cancer_SAM_v1](Model/ayoubkirouane__Breast-Cancer_SAM_v1/README.md) | BUSI `Val`，194 图像 | `fp32` | `seg-pytorch-npu` |
| [briaai__RMBG-1.4](Model/briaai__RMBG-1.4/README.md) |  | `fp32` | `seg-pytorch-npu` |
| [briaai__RMBG-2.0](Model/briaai__RMBG-2.0/README.md) |  | `fp32` | `seg-pytorch-npu` |
| [bwittmann__vesselFM](Model/bwittmann__vesselFM/README.md) | OCTA `public_manual_test`，6 体积 | `fp32` | `seg-pytorch-npu` |
| [facebook__detr-resnet-101-panoptic](Model/facebook__detr-resnet-101-panoptic/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__detr-resnet-50-panoptic](Model/facebook__detr-resnet-50-panoptic/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__mask2former-swin-base-coco-panoptic](Model/facebook__mask2former-swin-base-coco-panoptic/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__mask2former-swin-large-ade-semantic](Model/facebook__mask2former-swin-large-ade-semantic/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__mask2former-swin-large-cityscapes-semantic](Model/facebook__mask2former-swin-large-cityscapes-semantic/README.md) | Cityscapes `val`，500 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__mask2former-swin-large-coco-panoptic](Model/facebook__mask2former-swin-large-coco-panoptic/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__mask2former-swin-tiny-coco-instance](Model/facebook__mask2former-swin-tiny-coco-instance/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__mask2former-swin-tiny-coco-panoptic](Model/facebook__mask2former-swin-tiny-coco-panoptic/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__maskformer-swin-base-ade](Model/facebook__maskformer-swin-base-ade/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__maskformer-swin-base-coco](Model/facebook__maskformer-swin-base-coco/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__maskformer-swin-large-ade](Model/facebook__maskformer-swin-large-ade/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [facebook__maskformer-swin-large-coco](Model/facebook__maskformer-swin-large-coco/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-npu` |
| [fashn-ai__fashn-human-parser](Model/fashn-ai__fashn-human-parser/README.md) | ATR `author_seed42_holdout`，107 图像 | `fp32` | `seg-pytorch-npu` |
| [huyvux3005__manga109-segmentation-bubble](Model/huyvux3005__manga109-segmentation-bubble/README.md) | Manga109 `test`，969 图像 | `fp32` | `seg-yolo-npu` |
| [ibm-granite__granite-geospatial-uki-flooddetection](Model/ibm-granite__granite-geospatial-uki-flooddetection/README.md) | UKI-Flood `holdout`，9 遥感场景 | `fp32` | `npu-m04-feature5` |
| [joelseytre__toonout](Model/joelseytre__toonout/README.md) | ToonOut `validation`，123 图像 | `fp32` | `seg-pytorch-npu` |
| [jonathandinu__face-parsing](Model/jonathandinu__face-parsing/README.md) | CelebAMask-HQ `test`，2,824 图像 | `fp32` | `seg-pytorch-npu` |
| [keras-io__semantic-segmentation](Model/keras-io__semantic-segmentation/README.md) | Oxford-IIIT-Pet `test`，3,669 图像 | `fp32` | `seg-keras-cpu` |
| [keremberke__yolov8m-pcb-defect-segmentation](Model/keremberke__yolov8m-pcb-defect-segmentation/README.md) | PCB-Defect `valid`，25 图像 | `fp32` | `seg-yolo-npu` |
| [keremberke__yolov8n-pothole-segmentation](Model/keremberke__yolov8n-pothole-segmentation/README.md) | Pothole `valid`，5 图像 | `fp32` | `seg-yolo-npu` |
| [kitsumed__yolov8m_seg-speech-bubble](Model/kitsumed__yolov8m_seg-speech-bubble/README.md) | Manga109 `test`，969 图像 | `fp32` | `seg-yolo-npu` |
| [matei-dorian__segformer-b5-finetuned-human-parsing](Model/matei-dorian__segformer-b5-finetuned-human-parsing/README.md) | ATR `author_seed42_holdout`，107 图像 | `fp32` | `seg-pytorch-npu` |
| [mattmdjaga__segformer_b0_clothes](Model/mattmdjaga__segformer_b0_clothes/README.md) | ATR `author_seed42_holdout`，107 图像 | `fp32` | `seg-pytorch-npu` |
| [mattmdjaga__segformer_b2_clothes](Model/mattmdjaga__segformer_b2_clothes/README.md) | ATR `author_seed42_holdout`，107 图像 | `fp32` | `seg-pytorch-npu` |
| [microsoft__beit-base-finetuned-ade-640-640](Model/microsoft__beit-base-finetuned-ade-640-640/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [microsoft__beit-large-finetuned-ade-640-640](Model/microsoft__beit-large-finetuned-ade-640-640/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [nvidia__NV-Segment-CT](Model/nvidia__NV-Segment-CT/README.md) | MSD-Task09-Spleen `testing`，8 体积 | `fp16` | `seg-vista-npu` |
| [nvidia__segformer-b0-finetuned-ade-512-512](Model/nvidia__segformer-b0-finetuned-ade-512-512/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [nvidia__segformer-b0-finetuned-cityscapes-1024-1024](Model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/README.md) | Cityscapes `val`，500 图像 | `fp32` | `seg-pytorch-npu` |
| [nvidia__segformer-b1-finetuned-ade-512-512](Model/nvidia__segformer-b1-finetuned-ade-512-512/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [nvidia__segformer-b1-finetuned-cityscapes-1024-1024](Model/nvidia__segformer-b1-finetuned-cityscapes-1024-1024/README.md) | Cityscapes `val`，500 图像 | `fp32` | `seg-pytorch-npu` |
| [nvidia__segformer-b3-finetuned-ade-512-512](Model/nvidia__segformer-b3-finetuned-ade-512-512/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [nvidia__segformer-b5-finetuned-ade-640-640](Model/nvidia__segformer-b5-finetuned-ade-640-640/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [nvidia__segformer-b5-finetuned-cityscapes-1024-1024](Model/nvidia__segformer-b5-finetuned-cityscapes-1024-1024/README.md) | Cityscapes `val`，500 图像 | `fp32` | `seg-pytorch-npu` |
| [onnx-community__BEN2-ONNX](Model/onnx-community__BEN2-ONNX/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-keras-cpu` |
| [onnx-community__BiRefNet-ONNX](Model/onnx-community__BiRefNet-ONNX/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-keras-cpu` |
| [onnx-community__BiRefNet_lite-ONNX](Model/onnx-community__BiRefNet_lite-ONNX/README.md) | DIS5K `DIS-VD`，470 图像 | `fp32` | `seg-keras-cpu` |
| [openmmlab__upernet-convnext-small](Model/openmmlab__upernet-convnext-small/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [sayeed99__segformer-b2-fashion](Model/sayeed99__segformer-b2-fashion/README.md) | Fashion `validation_seed42_15pct`，6,779 图像 | `fp32` | `seg-pytorch-npu` |
| [sayeed99__segformer-b3-fashion](Model/sayeed99__segformer-b3-fashion/README.md) | Fashion `validation_seed42_15pct`，6,779 图像 | `fp32` | `seg-pytorch-npu` |
| [sayeed99__segformer_b3_clothes](Model/sayeed99__segformer_b3_clothes/README.md) | ATR `author_seed42_holdout`，107 图像 | `fp32` | `seg-pytorch-npu` |
| [shi-labs__oneformer_ade20k_dinat_large](Model/shi-labs__oneformer_ade20k_dinat_large/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [shi-labs__oneformer_ade20k_swin_large](Model/shi-labs__oneformer_ade20k_swin_large/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [shi-labs__oneformer_ade20k_swin_tiny](Model/shi-labs__oneformer_ade20k_swin_tiny/README.md) | ADE20K `validation`，2,000 图像 | `fp32` | `seg-pytorch-npu` |
| [skytnt__anime-seg](Model/skytnt__anime-seg/README.md) | AnimeSeg `validation_seed1_frozen`，460 图像 | `fp32` | `seg-pytorch-npu` |
| [tue-mps__coco_panoptic_eomt_large_640](Model/tue-mps__coco_panoptic_eomt_large_640/README.md) | COCO `val2017`，5,000 图像 | `fp32` | `seg-pytorch-qiuchuangxin-candidate` |
| [wanglab__MedSAM2](Model/wanglab__MedSAM2/README.md) | CAMUS `subgroup_testing`，100 序列 | `fp32` | `seg-medsam2-npu` |
| [yolo12138__segformer-b2-human-parse-24](Model/yolo12138__segformer-b2-human-parse-24/README.md) | ATR `author_seed42_holdout`，107 图像 | `fp32` | `seg-pytorch-npu` |

不同任务的指标、提示策略和计时单位不同，使用模型页及评测包的协议；单样本结果不代表全量精度。适配与历史运行记录见各模型的 `npu_fit.md`。
