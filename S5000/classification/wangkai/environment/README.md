# wk 分类模型环境

AIM-7B、swin-base-patch4-window7-224、EVA-02 Large、resnet-101、mobilevit-xx-small、vit-base-patch16-224-hentai 和 FacialEmoRecog 共用 wk-musa-s5000。依赖清单适用于 Linux x86_64、CPython 3.10 和 S5000 上的 MUSA SDK 5.2.0。

## 创建环境

```bash
PROJECT_DIR='/home/ecs-user/model inference for GPU adaptation'
WK_DIR="$PROJECT_DIR/classification/wk"
ENV_DIR="$WK_DIR/environment"
VENV_DIR="$HOME/.venvs/wk-musa-s5000"
WHEEL_CACHE="$HOME/.cache/wk-musa-s5000/wheelhouse"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  /usr/bin/python3.10 -m venv --copies "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -I -m pip install --no-index --find-links "$WHEEL_CACHE" -r "$ENV_DIR/wk-musa-s5000.txt"
"$VENV_DIR/bin/python" -I -m pip check
```

S5000 上使用上面记录的 wheel 缓存。需要重建缓存时，先从摩尔线程源下载 MUSA wheel，再从 PyPI 补齐依赖。

```bash
mkdir -p "$WHEEL_CACHE"
"$VENV_DIR/bin/python" -I -m pip download --no-deps --dest "$WHEEL_CACHE" \
  --index-url https://dl.mthreads.com/repo/api/pypi/pypi/simple \
  'torch==2.11.0.post2+musa5.2.0' 'torch-musa==2.11.0.post2+musa5.2.0' 'torchvision==0.26.0.post2+musa5.2.0'
"$VENV_DIR/bin/python" -I -m pip download --only-binary=:all: --dest "$WHEEL_CACHE" \
  --index-url https://pypi.org/simple --find-links "$WHEEL_CACHE" -r "$ENV_DIR/wk-musa-s5000.txt"
```

## 激活环境

```bash
PROJECT_DIR='/home/ecs-user/model inference for GPU adaptation'
WK_DIR="$PROJECT_DIR/classification/wk"
VENV_DIR="$HOME/.venvs/wk-musa-s5000"
IMAGENET_VAL="$PROJECT_DIR/dataset/imagenet-1k/val"

source "$VENV_DIR/bin/activate"
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VENV_DIR/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
export MUSA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
```

`MUSA_VISIBLE_DEVICES` 填入空闲物理卡编号。单卡映射后的设备名为 `musa:0`。可用 `mthreads-gmi` 查看卡号。

## 运行 AIM-7B

```bash
AIM_DIR="$WK_DIR/models/AIM-7B"
python -I -u "$AIM_DIR/inference.py" \
  --input "$IMAGENET_VAL" --result-dir "$AIM_DIR/result" \
  --device musa:0 --precision bfloat16 --batch-size 16 --num-workers 8
```

## 运行 Swin-Base

```bash
SWIN_DIR="$WK_DIR/models/swin-base-patch4-window7-224"
python -I -u "$SWIN_DIR/inference.py" \
  --input "$IMAGENET_VAL" --device musa:0 --batch-size 16
```

## 运行 EVA-02 Large

模型使用权重配置中的 448×448 验证预处理。使用上面的激活命令选择一张物理卡。

```bash
EVA_DIR="$WK_DIR/models/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"
python -I -u "$EVA_DIR/inference.py" \
  --input "$IMAGENET_VAL" --result-dir "$EVA_DIR/result" \
  --device musa:0 --precision bfloat16 --batch-size 16 --num-workers 8
```

## 运行 ResNet-101

ResNet-101 使用发布的 ImageNet-1K 1,000 类权重和仓库的图像预处理。默认 FP32、batch size 32、8 个数据加载进程。入口检查只使用一张可见 MUSA 显卡。

先按上面的命令激活 wk-musa-s5000，再准备权重。下载器固定上游 revision，逐文件校验大小和 SHA-256，默认写入模型的 weights/。

```bash
RESNET_DIR="$WK_DIR/models/resnet-101"
python -I -u "$RESNET_DIR/inference/download_weights.py" --endpoint https://hf-mirror.com
python -I "$RESNET_DIR/inference/download_weights.py" --verify-only
```

网络可直连 Hugging Face 时，可将 --endpoint 设为 https://huggingface.co。已校验的文件会复用，未完成的传输可以重试。

运行完整的 50,000 张验证图。

```bash
python -I -u "$RESNET_DIR/inference.py" \
  --input "$IMAGENET_VAL" --result-dir "$RESNET_DIR/result" \
  --device musa:0 --precision float32 --batch-size 32 --num-workers 8
```

小批量检查可在上述命令后追加 --limit 33。小批结果位于 result/smoke_*/，全量结果位于 result/imagenet_val_*/。每次运行生成 predictions.jsonl 和 summary.json。前者记录逐图 Top-5 类别、分数和真值，后者记录 Top-1/Top-5、显存和同步计时。

## 运行 MobileViT-XXS

apple/mobilevit-xx-small 使用 ImageNet-1K 的 1,000 类标签。入口使用仓库自带的预处理，先缩放，再中心裁剪到 256×256，并将 RGB 图像转换为模型要求的 BGR 顺序。默认使用 FP32、batch size 32 和 8 个数据加载进程。

按上面的命令激活共用环境，选择一张空闲物理显卡后运行。

```bash
MOBILEVIT_DIR="$WK_DIR/models/mobilevit-xx-small"
python -I -u "$MOBILEVIT_DIR/inference.py" \
  --input "$IMAGENET_VAL" --result-dir "$MOBILEVIT_DIR/result" \
  --device musa:0 --precision float32 --batch-size 32 --num-workers 8
```

inference.py 自动完成预测、输出转换，并调用项目公共 classification/evaluate.py 评分。公共评分依赖 scikit-learn、scipy、joblib 和 threadpoolctl，版本已锁定到同一份 wk-musa-s5000.txt。

每次运行自动保存 run.log、status.json 和 run_record.json。入口将所有输出限制在 mobilevit-xx-small/result/ 及其子目录，失败时也会保存日志和状态。

完整 50,000 张验证集结果在 result/imagenet_val_*/，小批量 --limit 33 的结果在 result/smoke_*/。predictions.jsonl 保存逐图 Top-5 预测，summary.json 保存百分比准确率和计时，standardized_classification/metrics.json 保存公共评分结果，准确率单位为 0 到 1 的比例。

需要重新下载权重时执行下列命令。下载器校验固定上游 revision 和 SHA-256。

```bash
python -I -u "$MOBILEVIT_DIR/inference/download_weights.py"
python -I "$MOBILEVIT_DIR/inference/download_weights.py" --verify-only
```

各脚本都会在各自模型的 result/ 下生成预测和评估摘要。

ViT 内容安全分类 vit-base-patch16-224-hentai 使用同一份 wk-musa-s5000.txt，新增的 pyarrow==25.0.1 用于读取共享数据中的 Parquet 图片。该 wheel 已缓存到上文的 WHEEL_CACHE。

完成上述环境激活并选择一张空闲物理卡后，从项目根目录运行 ViT 内容安全分类。

```bash
cd "$PROJECT_DIR"
python -I -u classification/wk/models/vit-base-patch16-224-hentai/inference.py
```

默认读取 dataset/NSFW-MultiDomain-Classification/ 中全部 26,483 条记录，完成三分类推理和公共 classification/evaluate.py 评分。五类源标签按模型 inference/label_mapping.json 中的近似规则投影为 safe、suggestive、explicit。结果及日志保存在该模型 result/ 下的独立运行目录。默认 FP32、batch size 16、4 个 CPU 数据加载进程，入口检查单卡可见性。追加 --limit 33 可以运行小批量流程。

<!-- bird-species-classifier environment -->
## 运行 bird-species-classifier

bird-species-classifier 与表中其他模型共用 wk-musa-s5000.txt；无需创建新环境或增加依赖。按本文前面的创建和激活步骤准备环境，再将 MUSA_VISIBLE_DEVICES 设置为一张空闲物理卡。

```bash
cd "$PROJECT_DIR"
BIRD_DIR="$WK_DIR/models/bird-species-classifier"
python -I -u "$BIRD_DIR/inference.py" \
  --input "$PROJECT_DIR/dataset/bird-species-dataset" \
  --split test --result-dir "$BIRD_DIR/result" \
  --device musa:0 --precision float32 --batch-size 32 --num-workers 8
```

默认测试集为 525 类、2,625 张图片。原生处理器输出 RGB 260×260，使用发布配置中的归一化参数。统一入口检查权重和数据、推理、格式转换并调用公共 classification/evaluate.py。预测、指标、日志、状态和运行记录都位于 bird-species-classifier/result/；--limit 33 仅检查少量图片，不代表完整准确率。
<!-- /bird-species-classifier environment -->

FacialEmoRecog 默认读取共享 dataset/FER2013/fer2013.csv 中 PrivateTest 的 3,589 张图片，使用同一份 wk-musa-s5000.txt。按上面的命令激活环境并设置单张空闲物理卡后，在项目根目录运行。

```bash
cd "$PROJECT_DIR"
python -I -u classification/wk/models/FacialEmoRecog/inference.py \
  --split PrivateTest --device musa:0 --precision float32 \
  --batch-size 16 --num-workers 4
```

入口负责灰度像素还原、RGB 转换、模型原生预处理、单卡推理、结果转换和公共 classification/evaluate.py 评分。FER2013 的七类标签按语义映射到模型编号，模型八类输出完整保留。所有结果与日志保存到 FacialEmoRecog/result/ 下。具体标签映射、预期输出与限制记录在模型 README.md 中。


## 运行 CvT-13

使用 wk-musa-s5000 环境并选择一张空闲 S5000。从项目根目录运行 python -I -u classification/wk/models/cvt-13/inference.py，数据默认使用共享 ImageNet-1K 验证集。入口执行推理并调用公共分类评分。


<!-- pokemon_classifier environment -->
## 运行 pokemon_classifier

使用同一 wk-musa-s5000.txt，选择一张空闲卡并按前文激活环境，从项目根目录运行：

    python -I -u classification/wk/models/pokemon_classifier/inference.py

默认测试 2321 张兼容图片、898 类，FP32，batch size 32，数据加载进程 0。预测、公共评测结果、日志与状态在该模型 result/。追加 --limit 33 检查小批量。


<!-- vit-base-beans environment -->
## 运行 vit-base-beans

使用 wk-musa-s5000.txt，按前文激活环境并选择一张空闲卡，从项目根目录运行：

    python -I -u classification/wk/models/vit-base-beans/inference.py

默认 Beans 测试集 128 张、三分类，FP32，batch size 32，数据加载进程 0。入口自动推理、转换并调用公共分类评测，结果和日志位于本模型 result/。追加 --limit 33 可检查流程；Top-5 不适用。

real-estate-image-classification 默认使用共享 MIT-Indoor67 测试子集和 wk-musa-s5000 环境。选择一张空闲物理卡后，从项目根目录运行 python -I -u classification/wk/models/real-estate-image-classification/inference.py。入口负责推理、转换和公共分类评测。


<!-- ai-image-detector-deploy environment -->
## 运行 ai-image-detector-deploy

使用 wk-musa-s5000.txt，按前文激活环境并选择一张空闲卡，从项目根目录运行：

    python -I -u classification/wk/models/ai-image-detector-deploy/inference.py

默认 CIFAKE 测试集 20,000 张、二分类，FP32，batch size 32，数据加载进程 0。统一入口推理、转换并调用公共分类评测；结果和日志保存在本模型 result/。追加 --limit 32 可检查流程；Top-5 不适用。

ai_vs_real_image_detection 默认读取共享 dataset/CIFAKE 测试 Parquet，使用 wk-musa-s5000 环境。选择一张物理卡后，从项目根目录运行 python -I -u classification/wk/models/ai_vs_real_image_detection/inference.py，入口自动调用公共分类评测。


<!-- wd-swinv2-tagger-v3-hf environment -->
## 运行 wd-swinv2-tagger-v3-hf

使用 wk-musa-s5000.txt，按前文创建及激活环境并选择一张空闲物理卡，从项目根目录运行：

    python -I -u classification/wk/models/wd-swinv2-tagger-v3-hf/inference.py

默认 5,000 张 Danbooru 图片，FP32、batch size 8、0 数据加载进程；入口调用公共 classification/evaluate.py 多标签协议。追加 --limit 9 可测试流程；输出在本模型 result/。


<!-- pedestrian_gender_recognition environment -->
## 运行 pedestrian_gender_recognition

共用 wk-musa-s5000.txt，按前文激活环境并选择一张空闲卡，从项目根目录运行：

    python -I -u classification/wk/models/pedestrian_gender_recognition/inference.py

默认 10,954 张 FairFace 验证图片，FP32，batch size 32，0 数据加载进程。推理和公共评测输出保存到本模型 result/。--limit 33 用于小批量检查。

nsfwfilter 默认读取共享 dataset/NSFW-MultiDomain-Classification 的 26,483 条记录，使用 wk-musa-s5000 环境。选择一张物理卡后，从项目根目录运行 python -I -u classification/wk/models/nsfwfilter/inference.py。入口自动转换输出并调用公共分类评测。

food-recognition-model 环境待确定。上游发布的 classification_model.h5 是占位文本，需要取得实际模型实现、权重及预处理后才能确定依赖并添加 model_environment.csv 映射。


<!-- AIM-600M environment -->
## 运行 AIM-600M

共用 wk-musa-s5000.txt。按照前文激活环境并选择一张空闲 GPU 后，从项目根目录运行：

    python -I -u classification/wk/models/AIM-600M/inference.py

默认 ImageNet-1K 验证集 50,000 张，FP32、batch size 8、8 个数据加载进程；入口完成推理与公共分类评测，输出在该模型 result/。追加 --limit 9 可做流程检查。

vit-large-patch32-384 默认读取共享 ImageNet-1K 验证集，使用 wk-musa-s5000 环境。选择一张物理卡后，从项目根目录运行 python -I -u classification/wk/models/vit-large-patch32-384/inference.py，入口自动完成推理和公共分类评测。


<!-- resnet-152 environment -->
## 运行 resnet-152

共用 wk-musa-s5000.txt，按前文激活环境并选择一张空闲 GPU，从项目根目录运行：

    python -I -u classification/wk/models/resnet-152/inference.py

默认 ImageNet-1K 验证集 50,000 张、FP32、batch size 32 和 8 个数据加载进程，入口推理并调用公共分类评测，结果位于本模型 result/。追加 --limit 33 可检查流程。


<!-- Qualcomm VIT -->
## 运行 Qualcomm VIT 原始 PyTorch 模型

共用 wk-musa-s5000.txt。按前文激活环境，选择一张空闲物理卡，从项目根目录运行：

    python -I -u classification/wk/models/VIT/inference.py

默认 ImageNet 验证集 50,000 张、FP32、batch 32、0 数据加载进程。入口完成公共分类评测，所有输出位于模型 result/；--limit 33 用于小批检查。运行的是 Qualcomm 官方源码指向的 torchvision ViT-B/16 IMAGENET1K_V1，不是 Qualcomm NPU 优化包。

## coreml-FastViT-T8
Uses wk-musa-s5000. MIL parsing packages coremltools==8.3.0 and protobuf==4.25.8 are model-local in inference/runtime, isolated from other models. See model README for creation and execution commands.


<!-- swin-base-patch4-window7-224-in22k -->
## 运行 Swin-Base IN22K 子集映射评测

共用 wk-musa-s5000.txt，激活并选择单卡后从项目根目录运行：

    python -I -u classification/wk/models/swin-base-patch4-window7-224-in22k/inference.py

默认从 ImageNet-1K 中评测 49,950 张、999 类（排除官方映射语义冲突的 teddy bear 类）、FP32、batch 32、0 数据加载进程。入口使用官方 22K→1K 映射后调用公共分类评测；所有输出在该模型 result/。--limit 33 检查小批量。

## roomclassifier
Uses the existing wk-musa-s5000 environment and wk-musa-s5000.txt. Activate /home/ecs-user/.venvs/wk-musa-s5000; set MUSA_HOME=/usr/local/musa and LD_LIBRARY_PATH to the environment lib and MUSA lib/lib64. Select exactly one GPU with MUSA_VISIBLE_DEVICES. See models/roomclassifier/README.md for complete commands. No additional packages required.

## siglip2-x256-explicit-content
Uses wk-musa-s5000.txt with no additional packages. Activate /home/ecs-user/.venvs/wk-musa-s5000. See models/siglip2-x256-explicit-content/README.md for complete single-GPU commands.


<!-- deit-base-patch16-224 -->
## 运行 DeiT-Base

共用 wk-musa-s5000.txt，按前文激活环境并选择单卡后，从项目根目录运行：

    python -I -u classification/wk/models/deit-base-patch16-224/inference.py

默认 ImageNet-1K 全部 50,000 张、FP32、batch 32、0 数据加载进程；入口完成公共评分，结果在本模型 result/。--limit 33 可检查流程。使用仓库发布处理器配置，详见模型 README。


<!-- deit-tiny-patch16-224 -->
## 运行 DeiT-Tiny

共用 wk-musa-s5000.txt，按前文激活环境并选择单卡后，从项目根目录运行：

    python -I -u classification/wk/models/deit-tiny-patch16-224/inference.py

默认 ImageNet-1K 全部 50,000 张、FP32、batch 32、0 数据加载进程；统一入口推理并调用公共分类评测，结果保存本模型 result/。--limit 33 用于小批检查。使用发布的处理器配置，实际参数记录在 summary.json。

## CommunityForensics-DeepfakeDet-ViT
Uses wk-musa-s5000.txt. The pinned corrected config selects CLIPImageProcessor via AutoImageProcessor; tested with transformers 4.51.3, which supports shortest_edge=440 and center_crop=384 for CLIP. Do not instantiate old ViTImageProcessor or resize directly to 384x384. See models/CommunityForensics-DeepfakeDet-ViT/README.md. No shared packages were upgraded.

## mit-b5
Uses the shared wk-musa-s5000.txt environment; no additional packages required. See models/mit-b5/README.md for activation and single-GPU commands. Native preprocessor resizes to 512x512; batch size defaults to 8.


<!-- age-gender-prediction -->
## 运行 age-gender-prediction

共用 wk-musa-s5000.txt，按前文激活并选择一张空闲 GPU，从项目根目录执行：

    python -I -u classification/wk/models/age-gender-prediction/inference.py

默认 UTKFace 本地 train 数据全部 23,704 条，FP32、batch 32、0 数据加载进程。统一入口调用公共分类及标量回归评测，输出只在该模型 result/。--limit 33 可检查小批量。训练重叠未核实，结果不属于独立测试成绩。


<!-- swinv2-tiny-patch4-window16-256 -->
## 运行 SwinV2-Tiny 256

共用 wk-musa-s5000.txt，按前文激活并选择单卡后从项目根目录运行：

    python -I -u classification/wk/models/swinv2-tiny-patch4-window16-256/inference.py

默认 ImageNet-1K 50,000 张、FP32、batch 32、0 数据加载进程、原生 256×256 预处理。入口完成公共评分，输出在该模型 result/；--limit 33 用于小批量检查。

## yolov8m-scene-classification
Uses the existing wk-musa-s5000 base plus model-local dependencies. Full dependency record: wk-yolov8-scene.txt; additional packages: yolov8-scene-extra.txt. Activate /home/ecs-user/.venvs/wk-musa-s5000; install additional packages only with `python -m pip install --no-deps --target "../models/yolov8m-scene-classification/inference/runtime" -r yolov8-scene-extra.txt` from this environment directory. The entry configures sys.path automatically. Do not replace the shared MUSA PyTorch. Model README describes the one-line model-local configuration-path patch and run commands.


<!-- AIorNot -->
## 运行 AIorNot

共用 wk-musa-s5000.txt，按前文激活并选择一张空闲 GPU，从项目根目录运行：

    python -I -u classification/wk/models/AIorNot/inference.py

默认 CIFAKE 测试集全部 20,000 条、FP32、batch 32、0 数据加载进程。自动将源标签 FAKE=0/REAL=1 转换为模型 AI=1/Real=0，并调用公共分类评测。所有输出在本模型 result/；--limit 33 为小批验证。

## eva02_large_patch14_448.mim_m38m_ft_in1k
Uses shared wk-musa-s5000.txt, with installed timm 1.0.24 and safetensors. No additional packages required. Independent ft_in1k weights and result directory; does not reuse ft_in22k_in1k weights. See model README for single-GPU execution. Defaults FP32, batch 4, native 448x448 transforms, eager attention.


<!-- resnet18.a1_in1k -->
## 运行 timm ResNet18 A1

共用 wk-musa-s5000.txt，按前文激活并选择单卡，从项目根目录运行：

    python -I -u classification/wk/models/resnet18.a1_in1k/inference.py

默认 ImageNet-1K 50,000 张、原生 timm 测试预处理 288×288、FP32、batch 32、0 数据加载进程；入口调用公共评分，输出在本模型 result/。--limit 33 用于小批检查。

## ViT_Deepfake_Detection
Uses existing wk-musa-s5000.txt; no additional packages required. See models/ViT_Deepfake_Detection/README.md for commands. Original Wvolf weights, native 224x224 preprocessing and local 140k-real-and-fake-faces test split, Real=0/Fake=1.

## Food-101-93M
Uses shared wk-musa-s5000.txt and the existing /home/ecs-user/.venvs/wk-musa-s5000 environment. No added packages required. Original SiglipForImageClassification checkpoint and native 224x224 image processor; local Food-101 validation split (25250 images). See model README for complete commands.

<!-- MambaVision-L2-1K -->
## 运行 MambaVision-L2-1K

使用现有共享 wk-musa-s5000.txt；本模型增加 einops==0.8.1，已保存在共享 wheelhouse。
按前文创建/激活 wk-musa-s5000，选择一张空闲 GPU，从项目根目录运行：

    python -I -u classification/wk/models/MambaVision-L2-1K/inference.py --batch-size 8

默认 ImageNet-1K 验证集 50,000 张、224×224、FP32、batch 8。入口包含预处理、严格加载原始权重、
MUSA 扫描算子适配、输出转换和公共评分。--limit 9 用于小批检查。全部输出在本模型 result/。
该模型以等价 PyTorch 仿射前缀扫描替换 CUDA 扩展，具体适配与数值验证见模型 README。

<!-- nsfw-image-detection -->
## 运行 nsfw-image-detection

使用现有 wk-musa-s5000.txt，已安装的 transformers 4.51.3、torch-musa、pyarrow 和 Pillow 即可，
没有新增依赖或创建额外环境。按前文创建/激活共享环境后，选择单张 GPU，从项目根目录执行：

    python -I -u classification/wk/models/nsfw-image-detection/inference.py --batch-size 32

默认评测本地 NSFW-MultiDomain-Classification 的 porn+neutral 子集，共 11,103 张；FP32、224×224、
0 数据加载进程，原始三分类输出保持不变。血腥暴力预测计为错误，但该类别召回率无法用此子集评估。
入口完成推理、转换和公共评测，全部输出在本模型 result/。--limit 33 用于小批验证。
详见模型 README 的映射和数据划分限制。

## beit-large-patch16-512
Uses existing wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; no added packages. Original BeitForImageClassification and BeitImageProcessor, native 512x512 resize with center crop disabled and mean/std 0.5. See model README for single-GPU FP32 batch-4 commands.

## vit_base_patch16_224.augreg2_in21k_ft_in1k
Uses existing wk-musa-s5000.txt and timm 1.0.24, with no additional packages. Original AugReg2 weights, native 224x224/crop_pct=0.9 normalization. Defaults FP32, batch 32, workers 8, eager attention. See model README for single-GPU commands.

## dinov2-base-finetuned-SkinDisease
Uses existing wk-musa-s5000.txt, no added packages. Original Dinov2ForImageClassification and BitImageProcessor; native preprocessing center crops to 224 despite config image_size=518. ISIC2018 five-class test subset, all 31 prediction classes retained. See model README for single-GPU commands.

<!-- eva02_large_patch14_clip_336.merged2b_ft_inat21 -->
## 运行 EVA02-Large CLIP iNaturalist 2021

使用现有 wk-musa-s5000.txt，共享环境已有 timm、safetensors、torch-musa 和 Pillow，无需新增依赖。
按前文创建/激活环境、选择单张 GPU 后，从项目根目录执行：

    python -I -u classification/wk/models/eva02_large_patch14_clip_336.merged2b_ft_inat21/inference.py --batch-size 4

默认使用 PlantNet Meta-Album 精确学名重叠子集：22 类、880 张；FP32、原生 336×336 预处理。
保留 10000 类分类头及原生 Top-5 排序，入口调用公共评测；全部输出在本模型 result/。
这是本地重叠子集，不是官方 iNaturalist 2021 验证集。--limit 23 用于覆盖全部22类的小批验证。

<!-- man_woman_face_image_detection -->
## 运行 man_woman_face_image_detection

使用现有 wk-musa-s5000.txt，无新增依赖。按前文创建/激活环境并选择一张 GPU，从项目根目录运行：

    python -I -u classification/wk/models/man_woman_face_image_detection/inference.py --batch-size 32

默认 FairFace validation 10954张，FP32、224x224、batch32；只读取根目录Parquet。
Male=0映射man=0，Female=1映射woman=1。入口完成推理、输出转换和公共评测；
全部结果在本模型result/。--limit 33为小批验证。模型README记录完整命令和评测范围。

## facial_age_image_detection
Uses existing wk-musa-s5000.txt, no added packages. UTKFace exact ages mapped to 23 bins; author notebook confirms 90 in 81-90, 91+ in 90+. Local data is marked train, not an independent holdout. See model README for single-GPU commands.

## clip-ViT-B-32-vision

Uses the existing wk-musa-s5000 virtual environment for PyTorch MUSA, Transformers 4.51.3, timm 1.0.24 and safetensors. wk-clip-vision.txt is the complete dependency specification (base plus CPU preparation extras). Keep shared packages unchanged: install clip-vision-extra.txt using `python -m pip install --no-deps --target "../models/clip-ViT-B-32-vision/inference/runtime" -r clip-vision-extra.txt` from this environment directory. These extras are loaded only by the model CPU preparation process. onnxruntime==1.20.1 is CPU-only and is never reported as GPU inference.

Activate `/home/ecs-user/.venvs/wk-musa-s5000/bin/activate`, export MUSA_HOME=/usr/local/musa and the venv/MUSA library paths, select exactly one GPU with MUSA_VISIBLE_DEVICES, then run the model inference.py with --device musa:0. See the model README for the complete smoke + full command. No new training or GPU run was performed during preparation.

<!-- SuSy -->
## 运行 SuSy

共用 wk-musa-s5000.txt。新增 scikit-image 0.25.2、ImageIO 2.38.0、lazy-loader 0.6、
tifffile 2025.5.10，已写入同一依赖清单并保存在共享wheelhouse；其余现有依赖未替换。
按前文创建/激活环境，选择单张GPU，从项目根目录运行：

    python -I -u classification/wk/models/SuSy/inference.py --batch-size 5

默认仅使用synthbuster_eval/synthbuster.zip的9000张合成图，FP32；
每张图按原生对比度选择最多5个224图块。batch-size为图块批量。
入口完成推理、图像级概率汇总及公共评测，所有输出在本模型result/。
主指标为总体/分生成来源的合成图检出率；无真实图片，无法评估误报率或ROC-AUC。
--limit 9为覆盖9个来源的小批检查。完整命令和汇总方法见模型README。

## MambaVision-B-1K

Environment: wk-musa-s5000.txt; mapping recorded in model_environment.csv. Reuses the shared `/home/ecs-user/.venvs/wk-musa-s5000` environment and einops==0.8.1; no package changes or CUDA mamba-ssm installation required. Pinned native B-model sources and its FP32 PyTorch selective-scan adaptation are independent in this model directory. CPU preparation verification passed; GPU experiment is left to the user.

Activate the shared venv, export MUSA_HOME=/usr/local/musa and LD_LIBRARY_PATH with the venv/lib, musa/lib and musa/lib64 directories, select exactly one GPU with MUSA_VISIBLE_DEVICES=5, then cd to `../models/MambaVision-B-1K` and run `python inference.py --device musa:0 --precision float32 --batch-size 8 --num-workers 4 --limit 32`, followed by the same command without --limit for full ImageNet validation. Full copyable commands and output descriptions are in that model README.

## beit-base-finetuned-ade-640-640

Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000. Activate the environment, set MUSA_HOME and LD_LIBRARY_PATH, select one MUSA_VISIBLE_DEVICES card, then run the model inference.py; see its README.

<!-- beit-large-finetuned-ade-640-640 -->
## BEiT ADE20K semantic segmentation
Use the shared wk-musa-s5000.txt environment; no additional dependencies.
From the project root run:
    python -I -u classification/wk/models/beit-large-finetuned-ade-640-640/inference.py
Model computes pixel confusion matrix and mIoU for the 2000-image ADE20K validation split.

## mattmdjaga__segformer_b2_clothes
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; see model README.

## nvidia__segformer-b0-finetuned-ade-512-512
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; select one GPU using MUSA_VISIBLE_DEVICES and see the model README.

## nvidia__segformer-b0-finetuned-cityscapes-1024-1024
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; select one GPU using MUSA_VISIBLE_DEVICES and see the model README.

## nvidia__segformer-b1-finetuned-ade-512-512
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; select one physical GPU and see model README.

## nvidia__segformer-b1-finetuned-cityscapes-1024-1024
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; select one physical GPU and see model README.

## nvidia__segformer-b3-finetuned-ade-512-512
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; select one physical GPU and see model README.

## nvidia__segformer-b5-finetuned-ade-640-640
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; select one physical GPU and see model README.

## nvidia__segformer-b5-finetuned-cityscapes-1024-1024
Uses wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000; select one physical GPU and see model README.

## onnx-community__BEN2-ONNX
Uses wk-musa-s5000.txt plus onnx-ben2-extra.txt installed under the model inference/vendor. See model README for ONNX-to-PyTorch MUSA adaptation and timing limits.

## onnx-community__BiRefNet-ONNX
Uses wk-musa-s5000.txt plus model-local onnx-birefnet-extra.txt; see the model README for graph adaptations and timing limits.

## onnx-community__BiRefNet_lite-ONNX
Uses wk-musa-s5000.txt and model-local onnx-birefnet-extra.txt; see the model README for graph adaptations and timing limits.

## openmmlab__upernet-convnext-small
Uses wk-musa-s5000.txt and local pycocotools 2.0.10 under inference/vendor. See the model README.

## sayeed99__segformer-b2-fashion
Uses wk-musa-s5000.txt and model-local pycocotools 2.0.10; see model README for ATR proxy mapping and timing.

## sayeed99__segformer-b3-fashion
Uses wk-musa-s5000.txt and model-local pycocotools 2.0.10; see model README for ATR proxy mapping and timing.

## sayeed99__segformer_b3_clothes
Uses wk-musa-s5000.txt and model-local pycocotools 2.0.10; see model README.

## shi-labs__oneformer_ade20k_dinat_large
Uses wk-musa-s5000 and model-local pycocotools; MUSA-compatible legacy NATTEN is missing. See model README.
