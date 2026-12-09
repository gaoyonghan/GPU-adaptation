# S5000 零样本图像分类
从包含 Zero-shot-classification/ 和 dataset/ 的项目根目录打开 Bash。新 S5000 需安装 MUSA 5.2 驱动、Docker 和 MT Container Toolkit。每个模型需保留 run-s5000.sh、inference.py、model_config.json、inference/ 和 weights/，统一评测使用 Zero-shot-classification/evaluate.py。ImageNet 和 PatchCamelyon 的索引随对应模型放在 inference/dataset_indexes/，评测数据放在项目的 dataset/ 下。将统一镜像包s5000-classification-unified-1.0.tar.gz及其s5000-classification-unified-1.0.tar.gz.sha256 校验文件放在 Zero-shot-classification/zhangqiao/environment/

## 1. 导入镜像

```bash
cd "/mnt/data/model inference for GPU adaptation"
PROJECT="$(pwd -P)"
IMAGE_DIR="$PROJECT/Zero-shot-classification/zhangqiao/environment"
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

镜像为 `zhangqiao-classification-s5000-unified:1.0`。已导入时可直接进行下一步。

## 2. 小样本推理

以 MobileCLIP-S2 为例。更换模型时修改 `MODEL_DIR`，根据模型索引准备所需数据子目录。`DATASET_ROOT` 指向项目的共享数据根目录。用 `mthreads-gmi` 确认物理卡空闲。

```bash
PROJECT="$(pwd -P)"
MODEL_DIR="$PROJECT/Zero-shot-classification/zhangqiao/models/apple__MobileCLIP-S2-OpenCLIP"
DATASET_ROOT="$PROJECT/dataset"
GPU=6
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" smoke
```

## 3. 全量推理与评测

```bash
bash "$MODEL_DIR/run-s5000.sh" "$DATASET_ROOT" "$GPU" full
```

启动脚本在推理完成后调用任务根目录的公共 `evaluate.py`。每次运行在模型的 `result/` 下创建独立目录，`metrics.json` 记录 Top-1 和前向耗时。

已有推理结果可在项目根目录单独评测。将路径替换为本次运行目录。

```bash
python3 -B Zero-shot-classification/evaluate.py --run-dir "$MODEL_DIR/result/<运行目录名>"
```

<details>
<summary>模型与数据集索引</summary>

| 模型 | S5000 全量评测数据 | `dataset/` 下的目录 | 样本数 | 历史 S5000 结果 |
|---|---|---|---:|---|
| apple__MobileCLIP-S2-OpenCLIP | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/apple__MobileCLIP-S2-OpenCLIP/result/run_001/metrics.json) |
| BAAI__AltCLIP | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/BAAI__AltCLIP/result/run_001/metrics.json) |
| Bingsu__clip-vit-large-patch14-ko | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/Bingsu__clip-vit-large-patch14-ko/result/run_001/metrics.json) |
| facebook__metaclip-2-worldwide-huge-quickgelu | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/facebook__metaclip-2-worldwide-huge-quickgelu/result/run_001/metrics.json) |
| facebook__metaclip-b32-400m | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/facebook__metaclip-b32-400m/result/run_002/metrics.json) |
| facebook__metaclip-h14-fullcc2.5b | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/facebook__metaclip-h14-fullcc2.5b/result/run_001/metrics.json) |
| facebook__PE-Core-G14-448 | ImageNet-A test | `imagenet-a` | 7,500 | [指标](zhangqiao/models/facebook__PE-Core-G14-448/result/run_001/metrics.json) |
| facebook__PE-Core-L14-336 | ImageNet-A test | `imagenet-a` | 7,500 | [指标](zhangqiao/models/facebook__PE-Core-L14-336/result/run_001/metrics.json) |
| flaviagiammarino__pubmed-clip-vit-base-patch32 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/flaviagiammarino__pubmed-clip-vit-base-patch32/result/run_001/metrics.json) |
| flax-community__clip-rsicd-v2 | RSICD 有标签测试子集 | `rsicd` | 1,027 | [指标](zhangqiao/models/flax-community__clip-rsicd-v2/result/run_001/metrics.json) |
| geolocal__StreetCLIP | Country211 · MMEB test | `country211` | 1,000 | [指标](zhangqiao/models/geolocal__StreetCLIP/result/run_001/metrics.json) |
| google__medsiglip-448 | PatchCamelyon test | `pcam_test` | 32,768 | [指标](zhangqiao/models/google__medsiglip-448/result/run_002/metrics.json) |
| google__siglip-base-patch16-224 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-base-patch16-224/result/run_002/metrics.json) |
| google__siglip-base-patch16-256-multilingual | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-base-patch16-256-multilingual/result/run_002/metrics.json) |
| google__siglip-base-patch16-512 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-base-patch16-512/result/run_002/metrics.json) |
| google__siglip-so400m-patch14-224 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-so400m-patch14-224/result/run_001/metrics.json) |
| google__siglip-so400m-patch14-384 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-so400m-patch14-384/result/run_001/metrics.json) |
| google__siglip-so400m-patch16-256-i18n | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip-so400m-patch16-256-i18n/result/run_001/metrics.json) |
| google__siglip2-base-patch16-224 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch16-224/result/run_001/metrics.json) |
| google__siglip2-base-patch16-512 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch16-512/result/run_001/metrics.json) |
| google__siglip2-base-patch16-naflex | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch16-naflex/result/run_001/metrics.json) |
| google__siglip2-base-patch32-256 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-base-patch32-256/result/run_001/metrics.json) |
| google__siglip2-giant-opt-patch16-384 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-giant-opt-patch16-384/result/run_001/metrics.json) |
| google__siglip2-large-patch16-512 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-large-patch16-512/result/run_001/metrics.json) |
| google__siglip2-so400m-patch14-384 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-so400m-patch14-384/result/run_001/metrics.json) |
| google__siglip2-so400m-patch16-512 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-so400m-patch16-512/result/run_001/metrics.json) |
| google__siglip2-so400m-patch16-naflex | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/google__siglip2-so400m-patch16-naflex/result/run_001/metrics.json) |
| google__tipsv2-b14 | ImageNet-1K validation · 训练集参考向量 20-NN | `imagenet-1k/tipsv2_reference 及同级数据` | 50,000 | [指标](zhangqiao/models/google__tipsv2-b14/result/run_001/metrics.json) |
| google__tipsv2-g14 | ImageNet-1K validation · 训练集参考向量 20-NN | `imagenet-1k/tipsv2_reference 及同级数据` | 50,000 | [指标](zhangqiao/models/google__tipsv2-g14/result/run_001/metrics.json) |
| google__tipsv2-l14 | ImageNet-1K validation · 训练集参考向量 20-NN | `imagenet-1k/tipsv2_reference 及同级数据` | 50,000 | [指标](zhangqiao/models/google__tipsv2-l14/result/run_001/metrics.json) |
| HuggingFaceM4__siglip-so400m-14-980-flash-attn2-navit | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/HuggingFaceM4__siglip-so400m-14-980-flash-attn2-navit/result/run_001/metrics.json) |
| imageomics__bioclip | Meta-Album 七个子集 | `bioclip_meta_album` | 16,200 | [指标](zhangqiao/models/imageomics__bioclip/result/run_001/metrics.json) |
| imageomics__bioclip-2 | Meta-Album 七个子集 | `bioclip_meta_album` | 16,200 | [指标](zhangqiao/models/imageomics__bioclip-2/result/run_001/metrics.json) |
| intfloat__mmE5-mllama-11b-instruct | Country211 · MMEB test | `country211` | 1,000 | [指标](zhangqiao/models/intfloat__mmE5-mllama-11b-instruct/result/run_001/metrics.json) |
| kakaobrain__align-base | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/kakaobrain__align-base/result/run_001/metrics.json) |
| laion__CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/result/run_001/metrics.json) |
| laion__CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup/result/run_001/metrics.json) |
| laion__CLIP-ViT-B-16-laion2B-s34B-b88K | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-B-16-laion2B-s34B-b88K/result/run_001/metrics.json) |
| laion__CLIP-ViT-B-32-laion2B-s34B-b79K | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-B-32-laion2B-s34B-b79K/result/run_001/metrics.json) |
| laion__CLIP-ViT-bigG-14-laion2B-39B-b160k | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-bigG-14-laion2B-39B-b160k/result/run_001/metrics.json) |
| laion__CLIP-ViT-g-14-laion2B-s34B-b88K | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-g-14-laion2B-s34B-b88K/result/run_001/metrics.json) |
| laion__CLIP-ViT-H-14-laion2B-s32B-b79K | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-H-14-laion2B-s32B-b79K/result/run_001/metrics.json) |
| laion__CLIP-ViT-L-14-DataComp.XL-s13B-b90K | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-L-14-DataComp.XL-s13B-b90K/result/run_001/metrics.json) |
| laion__CLIP-ViT-L-14-laion2B-s32B-b82K | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/laion__CLIP-ViT-L-14-laion2B-s32B-b82K/result/run_001/metrics.json) |
| lyua1225__clip-huge-zh-75k-steps-bs4096 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/lyua1225__clip-huge-zh-75k-steps-bs4096/result/run_002/metrics.json) |
| Marqo__marqo-fashionCLIP | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/Marqo__marqo-fashionCLIP/result/run_002/metrics.json) |
| Marqo__marqo-fashionSigLIP | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/Marqo__marqo-fashionSigLIP/result/run_001/metrics.json) |
| microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 | PatchCamelyon test | `pcam_test` | 32,768 | [指标](zhangqiao/models/microsoft__BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/result/run_001/metrics.json) |
| microsoft__LLM2CLIP-EVA02-L-14-336 | ImageNet-1K validation | `imagenet-1k-parquet` | 50,000 | [指标](zhangqiao/models/microsoft__LLM2CLIP-EVA02-L-14-336/result/s5000_full_20261206T043609773730Z/metrics.json) |
| OFA-Sys__chinese-clip-vit-base-patch16 | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-base-patch16/result/run_002/metrics.json) |
| OFA-Sys__chinese-clip-vit-huge-patch14 | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-huge-patch14/result/run_002/metrics.json) |
| OFA-Sys__chinese-clip-vit-large-patch14 | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-large-patch14/result/run_002/metrics.json) |
| OFA-Sys__chinese-clip-vit-large-patch14-336px | Chinese CLIP 六个测试集 | `chinese_clip_*、voc2007` | 55,353 | [指标](zhangqiao/models/OFA-Sys__chinese-clip-vit-large-patch14-336px/result/run_002/metrics.json) |
| openai__clip-vit-base-patch16 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/openai__clip-vit-base-patch16/result/run_001/metrics.json) |
| openai__clip-vit-base-patch32 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/openai__clip-vit-base-patch32/result/run_001/metrics.json) |
| openai__clip-vit-large-patch14 | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/openai__clip-vit-large-patch14/result/run_002/metrics.json) |
| openai__clip-vit-large-patch14-336 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/openai__clip-vit-large-patch14-336/result/run_001/metrics.json) |
| OysterQAQ__DanbooruCLIP | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/OysterQAQ__DanbooruCLIP/result/run_001/metrics.json) |
| patrickjohncyh__fashion-clip | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/patrickjohncyh__fashion-clip/result/run_001/metrics.json) |
| philschmid__clip-zero-shot-image-classification | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/philschmid__clip-zero-shot-image-classification/result/run_001/metrics.json) |
| q-future__one-align | LIVE-Challenge MOS 五分类 | `onealign` | 1,169 | [指标](zhangqiao/models/q-future__one-align/result/s5000_full_20261206T043434813976Z/metrics.json) |
| qihoo360__fg-clip2-base | BoxClass-CN validation | `fgclip_box` | 66,258 | [指标](zhangqiao/models/qihoo360__fg-clip2-base/result/s5000_full_20261206T034923737485Z/metrics.json) |
| timm__ViT-B-16-SigLIP | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-B-16-SigLIP/result/run_001/metrics.json) |
| timm__ViT-L-16-SigLIP-384 | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-L-16-SigLIP-384/result/run_001/metrics.json) |
| timm__ViT-SO400M-14-SigLIP | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-SO400M-14-SigLIP/result/run_001/metrics.json) |
| timm__ViT-SO400M-14-SigLIP-384 | WebDataset 十六个测试集 | `wds_*` | 170,410 | [指标](zhangqiao/models/timm__ViT-SO400M-14-SigLIP-384/result/run_001/metrics.json) |
| UCSC-VLAA__ViT-L-16-HTxt-Recap-CLIP | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/UCSC-VLAA__ViT-L-16-HTxt-Recap-CLIP/result/run_001/metrics.json) |
| vinid__plip | Kather CRC 验证集 | `kather_crc_val_he_7k` | 7,180 | [指标](zhangqiao/models/vinid__plip/result/run_003/metrics.json) |
| wisdomik__QuiltNet-B-32 | PatchCamelyon test | `pcam_test` | 32,768 | [指标](zhangqiao/models/wisdomik__QuiltNet-B-32/result/run_002/metrics.json) |
| woweenie__open-clip-vit-h-nsfw-finetune | Cashbox NSFW v6 | `nsfw_cashbox_v6` | 40,928 | [指标](zhangqiao/models/woweenie__open-clip-vit-h-nsfw-finetune/result/run_001/metrics.json) |
| yuvalkirstain__PickScore_v1 | ImageNet-1K validation | `imagenet-1k` | 50,000 | [指标](zhangqiao/models/yuvalkirstain__PickScore_v1/result/run_002/metrics.json) |
| zer0int__CLIP-GmP-ViT-L-14 | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__CLIP-GmP-ViT-L-14/result/run_001/metrics.json) |
| zer0int__CLIP-SAE-ViT-L-14 | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__CLIP-SAE-ViT-L-14/result/run_001/metrics.json) |
| zer0int__LongCLIP-GmP-ViT-L-14 | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__LongCLIP-GmP-ViT-L-14/result/run_001/metrics.json) |
| zer0int__LongCLIP-SAE-ViT-L-14 | ObjectNet-MVT 50 类诊断集 | `objectnet_mvt/extracted/data_release_2023` | 4,771 | [指标](zhangqiao/models/zer0int__LongCLIP-SAE-ViT-L-14/result/run_001/metrics.json) |

</details>
