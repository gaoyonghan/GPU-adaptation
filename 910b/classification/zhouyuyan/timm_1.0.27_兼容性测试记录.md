# 周雨燕组 timm 1.0.27 兼容性测试记录

2026 年 12 月 8 日，`zhouyuyan-910b` 的 45 个分类模型全部通过 910B 冒烟推理和统一 `evaluate.py` 评测，共 46 个评测包、344 条评测样本记录。4 个锁定 `timm==1.0.27` 的模型均直接从该 venv 导入。正式保留 `timm 1.0.27`。

## 环境基线和复核

- 变更前 `pip show timm` 显示 1.0.29，安装位置为 `/data/lijianxu/env/zhouyuyan/classification/zhouyuyan-910b/lib/python3.11/site-packages`。安装器为 pip，运行包及元数据原先软链接到 `/data/lijianxu/env/shared/npu-m06-classification/lib/python3.11/site-packages`。直接依赖是 torch、torchvision、PyYAML、huggingface-hub、safetensors。`open_clip_torch 3.3.0` 依赖 timm。
- 变更前 `pip check` 已报告 `op-compile-tool 0.1.0` 声明的 `getopt`、`inspect`、`multiprocessing` 缺失，这三个名称对应 Python 标准库。变更后两台容器均复现相同检查结果。按包名与版本核对，变化只有 timm 1.0.29 → 1.0.27。附录记录变更前未加载 CANN 的 venv 冻结清单。
- 1.0.29 wheel SHA-256 为 `4266486e355c9beb9432e689de580d09e2efe7fa92a9a79e76c03e7763eac724`。1.0.27 wheel SHA-256 为 `5ff07c9ddf53cbada88eab1c93ff175c64cab683b5a2fddf863bcee985926f89`。
- 首次试装沿目录软链接改写了上级共享环境的 124 个文件。已用与原 `RECORD` 一致的 1.0.29 wheel 逐项恢复，全量复核该安装记录的 319 项带哈希文件通过，并确认上级环境导入版本为 1.0.29。下表仅采纳周雨燕 venv 独立安装 1.0.27 后重跑的结果。
- 正式安装后，两台容器均从周雨燕 venv 本地 `timm/__init__.py` 导入 1.0.27，`importlib.metadata` 仅返回一个 timm 发行版，315 项带哈希的安装文件通过校验。
- 如需恢复原形态，在该 venv 停用后移开其 `site-packages` 下本地 `timm/` 和 `timm-1.0.27.dist-info/`，将 `timm` 与 `timm-1.0.29.dist-info` 分别重新软链接至上述上级 `site-packages` 内同名路径。复核导入版本、`pip freeze` 和 `pip check`。

## 验证口径

- CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用两台容器的五张卡，每个模型独占一张，复用原冒烟样本数和模型入口。统一评测在冒烟推理完成后执行。
- 比较历史 `run_smoke` 的相同 sample_id 和标签，共对齐 344/344 条。Top-1 类别与完整 Top-k 排序均一致。各评测包可比的 Top-1 和 Top-5 指标差值均为 0 个百分点。1,484 个同类分数的最大绝对差为 `1.70469e-5`，平均绝对差为 `7.76310e-8`。本次覆盖冒烟样本的兼容性，历史全量结果保留原验证口径。
- 45 个模型的权重和数据集路径均可用。YOLO 在单卡容器因 OpenCV 缺少 `libGL.so.1` 在导入阶段中断。使用四卡容器按原适配条件复测，推理和统一评测均通过。未观察到因 timm 降级导致的导入、推理或评测失败。

## 逐模型结果

`*` 为锁定 timm 1.0.27 的模型。多个评测包的 Top 指标按包依次列出，`—` 表示 Top-5 不适用。

| 模型 | 样本 | 冒烟 | 统一评测 | Top-1 | Top-5 | Top-k 排序一致 | 最大分数绝对差 |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `aaraki_vit-base-patch16-224-in21k-finetuned-cifar10` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 0 |
| `abhilash88_age-gender-prediction` | 8 | 通过 | 通过 | 62.50% | — | 8/8 | 0 |
| `andupets_real-estate-image-classification` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 0 |
| `apple_AIM-600M` | 8 | 通过 | 通过 | 37.50% | 100.00% | 8/8 | 0 |
| `apple_AIM-7B` | 8 | 通过 | 通过 | 75.00% | 100.00% | 8/8 | 0 |
| `apple_mobilevit-xx-small` | 8 | 通过 | 通过 | 50.00% | 87.50% | 8/8 | 0 |
| `buildborderless_CommunityForensics-DeepfakeDet-ViT` | 8 | 通过 | 通过 | 100.00% | — | 8/8 | 0 |
| `chriamue_bird-species-classifier` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 0 |
| `cledoux42_Ethnicity_Test_v003` | 8 | 通过 | 通过 | 87.50% | 100.00% | 8/8 | 0 |
| `dennisjooo_Birds-Classifier-EfficientNetB2` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 0 |
| `dima806_ai_vs_real_image_detection` | 8 | 通过 | 通过 | 12.50% | — | 8/8 | 0 |
| `dima806_facial_age_image_detection` | 8 | 通过 | 通过 | 25.00% | 100.00% | 8/8 | 0 |
| `dima806_man_woman_face_image_detection` | 8 | 通过 | 通过 | 62.50% | — | 8/8 | 0 |
| `dima806_skin_types_image_detection` | 8 | 通过 | 通过 | 62.50% | — | 8/8 | 0 |
| `facebook_convnext-tiny-224` | 8 | 通过 | 通过 | 75.00% | 100.00% | 8/8 | 0 |
| `facebook_deit-base-patch16-224` | 8 | 通过 | 通过 | 62.50% | 100.00% | 8/8 | 0 |
| `facebook_deit-tiny-patch16-224` | 8 | 通过 | 通过 | 50.00% | 87.50% | 8/8 | 0 |
| `haywoodsloan_ai-image-detector-deploy` | 8 | 通过 | 通过 | 87.50% | — | 8/8 | 0 |
| `HPAI-BSC_SuSy` | 2 | 通过 | 通过 | 100.00% | 100.00% | 2/2 | 0 |
| `Hrishikesh332_autotrain-meme-classification-42897109437` | 8 | 通过 | 通过 | 100.00% | — | 8/8 | 0 |
| `imfarzanansari_skintelligent-acne` | 8 | 通过 | 通过 | 12.50% | 100.00% | 8/8 | 0 |
| `imjeffhi_pokemon_classifier` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 0 |
| `IrshadG_Clothes_Classification_hnm_1` | 8 | 通过 | 通过 | 50.00% | 100.00% | 8/8 | 0 |
| `Jayanth2002_dinov2-base-finetuned-SkinDisease` | 8 | 通过 | 通过 | 0.00% | 87.50% | 8/8 | 0 |
| `keremberke_yolov8m-scene-classification` | 8 | 通过 | 通过 | 0.00% | 0.00% | 8/8 | 0 |
| `lazyturtl_roomclassifier` | 8 | 通过 | 通过 | 87.50% | 100.00% | 8/8 | 0 |
| `microsoft_cvt-13` | 8 | 通过 | 通过 | 50.00% | 100.00% | 8/8 | 0 |
| `microsoft_swin-base-patch4-window7-224-in22k` | 16 | 通过 | 通过 | 50.00% / 62.50% | 62.50% / 75.00% | 16/16 | 0 |
| `microsoft_swinv2-tiny-patch4-window16-256` | 8 | 通过 | 通过 | 75.00% | 100.00% | 8/8 | 0 |
| `microsoft_swinv2-tiny-patch4-window8-256` | 2 | 通过 | 通过 | 50.00% | 100.00% | 2/2 | 0 |
| `Nahrawy_AIorNot` | 8 | 通过 | 通过 | 37.50% | — | 8/8 | 0 |
| `nateraw_vit-base-beans` | 2 | 通过 | 通过 | 100.00% | — | 2/2 | 0 |
| `nateraw_vit-base-patch16-224-cifar10` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 0 |
| `NTQAI_pedestrian_gender_recognition` | 8 | 通过 | 通过 | 100.00% | — | 8/8 | 0 |
| `nvidia_mit-b5` | 8 | 通过 | 通过 | 50.00% | 100.00% | 8/8 | 0 |
| `prithivMLmods_Food-101-93M` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 0 |
| `Rajaram1996_FacialEmoRecog` | 8 | 通过 | 通过 | 37.50% | 75.00% | 8/8 | 0 |
| `timm_eva02_large_patch14_448.mim_m38m_ft_in1k` * | 8 | 通过 | 通过 | 75.00% | 100.00% | 8/8 | 1.70469e-5 |
| `timm_eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` * | 8 | 通过 | 通过 | 87.50% | 100.00% | 8/8 | 0 |
| `timm_eva02_large_patch14_clip_336.merged2b_ft_inat21` | 8 | 通过 | 通过 | 100.00% | 100.00% | 8/8 | 9.95398e-6 |
| `timm_resnet18.a1_in1k` * | 8 | 通过 | 通过 | 50.00% | 100.00% | 8/8 | 0 |
| `timm_vit_base_patch16_224.augreg2_in21k_ft_in1k` * | 8 | 通过 | 通过 | 62.50% | 100.00% | 8/8 | 0 |
| `tonyassi_fashion-clothing-decade` | 8 | 通过 | 通过 | 12.50% | 25.00% | 8/8 | 0 |
| `WinKawaks_vit-small-patch16-224` | 2 | 通过 | 通过 | 50.00% | 100.00% | 2/2 | 0 |
| `Wvolf_ViT_Deepfake_Detection` | 8 | 通过 | 通过 | 50.00% | — | 8/8 | 0 |

## 变更前冻结依赖

```text
absl-py==2.5.0
accelerate==1.2.1
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiosignal==1.4.0
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
asttokens==3.0.2
attrs==26.1.0
beartype==0.23.1
blis==1.3.4
catalogue==2.0.10
certifi==2026.7.22
charset-normalizer==3.5.1
click==8.5.1
cloudpathlib==0.26.0
cloudpickle==3.1.2
confection==1.3.4
contourpy==1.3.3
cycler==0.12.1
cymem==2.0.16
datasets==5.0.1
decorator==5.3.1
dill==0.3.8
einops==0.8.1
executing==2.3.0
fastai==2.8.2
fastcore==1.8.18
fastdownload==0.0.8
fastprogress==1.0.5
fasttransform==0.0.2
filelock==4.0.1
fonttools==4.68.0
frozenlist==1.8.0
fsspec==2024.9.0
ftfy==6.3.1
grpcio==1.85.3
h11==0.16.0
httpcore==1.0.9
httpx==0.28.1
huggingface-hub==0.27.1
idna==3.20
ipython==9.18.1
ipython_pygments_lexers==1.1.1
jedi==0.20.1
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
Markdown==3.11.3
markdown-it-py==4.3.0
MarkupSafe==3.0.3
matplotlib==3.11.2
matplotlib-inline==0.2.2
mdurl==0.1.2
ml_dtypes==0.6.0
mpmath==1.3.0
multidict==6.9.0
multiprocess==0.70.16
murmurhash==1.0.16
networkx==3.6.1
numpy==2.1.3
open_clip_torch==3.3.0
opencv-python==4.11.0.86
packaging @ file:///home/conda/feedstock_root/build_artifacts/bld/rattler-build_packaging_1785888127/work
pandas==3.0.6
parso==0.8.7
pexpect==4.9.0
pillow==11.0.0
plum-dispatch==2.10.1
preshed==3.0.15
prompt_toolkit==3.0.53
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
ptyprocess==0.7.0
pure_eval==0.2.4
pyarrow==26.0.1
pydantic==2.14.3
pydantic_core==2.50.4
Pygments==2.21.0
pyparsing==3.3.3
python-dateutil==2.9.0.post0
PyYAML==6.0.2
regex==2026.9.10
requests==2.34.2
rich==15.0.0
safetensors==0.4.5
scikit-learn==1.6.0
scipy==1.17.1
seaborn==0.13.2
sentry-sdk==2.75.0
shellingham==1.5.4
six==1.17.0
smart_open==9.0.5
spacy==3.8.18
spacy-legacy==3.0.12
spacy-loggers==1.0.5
srsly==2.5.6
stack-data==0.6.3
sympy==1.14.0
tensorboard==2.21.0
tensorboard-data-server==0.7.2
thinc==8.3.14
thop==0.1.1.post2209072238
threadpoolctl==3.7.0
timm==1.0.29
tokenizers==0.21.4
torch==2.7.1+cpu
torch_npu==2.7.1.post2
torchvision==0.22.1+cpu
tornado==6.5.10
tqdm==4.67.1
traitlets==5.16.1
transformers==4.47.0
typer==0.29.2
typing-inspection==0.4.5
typing_extensions==4.16.0
ultralytics==8.0.35
urllib3==2.8.0
wasabi==1.1.3
wcwidth==0.8.4
weasel==1.0.1
Werkzeug==3.1.9
wrapt==2.5.2
xxhash==4.0.1
yarl==1.25.1
```
