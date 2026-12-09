# ustc-community/dfine-xlarge-coco：S5000 部署

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/ustc-community-dfine-xlarge-coco/weights/`。

```bash
bash detection/run-s5000.sh 'ustc-community-dfine-xlarge-coco' "$GPU" smoke
```

已使用发布者原始 D-FINE xlarge 在 S5000 上完成 **COCO2017 val2017 全部 5000 张图、80 个类别和 36781 条官方标注**的推理及统一评分。

| AP | AP50 | 平均纯前向推理时间（ms/张） |
|---:|---:|---:|
| 55.764719% | 73.747152% | 47.495821 |

累计同步纯前向 237.479102588 秒，实际计时 5000 张。FP32、batch=1、640×640 输入，卷积和矩阵乘法 TF32 均关闭。真实首图预热 20 次并排除；逐图同步计时包括原版模型前向和检测头，排除读图、CPU 预处理、数据传输、CPU 后处理、评分和保存。

## 原始模型与原生实现

发布者原始 `model.safetensors` 为 **251619400 字节**，固定 revision `ea4f6be7350bbe3c199ec6febc74168346cb5a68`，SHA256 `3ac6ea37c6c995ed65a10beeda703249e97aac1bb40bda18cfaa1c2f6cdca4c5`。未训练、量化或替换权重，未修改上游模型源码。

使用原生 Transformers **5.9.0** `DFineForObjectDetection`，eager attention、`decoder_method=default`；可变形注意力保持原生 PyTorch `grid_sample` 路径，双线性插值、zero padding、`align_corners=False`，不需要自定义 CUDA 扩展。HGNetV2 骨干配置 `depths=[3,4,6,3]`，实际 `stage_num_blocks=[1,2,5,2]`、`stage_out_channels=[128,512,1024,2048]`；编码器隐藏维度384，6层解码器、`d_model=256`、300 queries。

原版 `RTDetrImageProcessor` 使用 TorchVision CPU 后端：RGB、双线性直接 resize 到640×640、FP32 /255，不做 mean/std 标准化、不填充。原生后处理对 query×80类做 sigmoid 后全局 top300，阈值0，无 NMS。连续模型 label 0～79 按官方 COCO80 顺序映射回原始稀疏 category ID，并逐项核对六个名称别名。

## CPU／MUSA三图精度核验

初次沿用small模型的逐元素原始张量门槛（logits：atol=1e-3、rtol=1e-3；归一化框：atol=1e-4、rtol=1e-3）**未完全满足**。保留的严格比较记录共有 2 个logit元素和 1 个框坐标元素超出旧门槛；原始归一化cxcywh框最大差为 0.000776350，即640输入尺度约 0.496864 像素。旧门槛仍原样记在 `runtime_validation.json/tolerances`，`legacy_raw_comparison_passed=false`。诊断中第三张图的两个旧logit超限元素均未进入最终Top300；一次最终score旧门槛超限为 car 0.0793563→0.0795416（约0.000185296差）。诊断中记录的第三张图CPU和MUSA各自重复前向对照均保持一致。

本次 `runtime_validation.status=passed` **仅表示原生最终检测接口通过**：对真实COCO图139、39769、289594的同一预处理FP32输入，保留原生sigmoid和全局Top300；要求每图Top300 query/class集合完全相同、逐框身份相同、对应框IoU≥0.999、最终score按atol=0.001和rtol=0.001逐项比较。900个最终检测的集合和身份全部一致，实测最小对应IoU为 **0.999716722**，原图xyxy最大差 **0.107635498像素**，最终score最大差 **0.000185296**。未修改权重、模型结构、FP32数学设置或评分脚本。

这是三张图的最终接口一致性核验，不能据此声称旧原始张量门槛全部通过，亦不证明全部5000张图的CPU和MUSA AP相同。`precision_diagnostic.json`、`precision_diagnostic.log`、`precision_diagnostic_outputs.npz` 和 `precision_postprocess_comparison.json` 保存原始失败历史、重复前向和最终后处理分析，均随交付归档。

## 评分与证据

统一 `detection/evaluate.py` 保持原样，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox：IoU0.50～0.95、步长0.05、101 recall点、maxDets=[1,10,100]。完整官方标注及全部图片记录保持原样。

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/ustc-community-dfine-xlarge-coco`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/ustc-community-dfine-xlarge-coco/result/coco2017_val_20261125T012302_560718Z/summary.txt'
```

本次结果位于 `result/coco2017_val_20261125T012302_560718Z/`，包含 `run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、`standardized_detection/`、`summary.txt` 和 `delivery_audit.json`。标准 bundle 保存原始标注、预测、评分协议及对应 SHA256。审计确认5000图覆盖、80类映射、36781条官方标注完整保持、逐图计时汇总和评分脚本哈希。

`result/runtime_validation.json` 保存三张真实 COCO 图的CPU/MUSA FP32最终Top300接口核验及旧原始张量比较记录；通过范围与旧门槛未完全满足的情况见上节。`evaluation_sources/` 保存入口、适配器、验证和审计脚本、原始配置及文件清单、统一评分脚本、sources 中的小型来源资料、隔离 requirements、可用环境元数据、当前模型的单行环境登记，以及可用的原生 D-FINE/RT-DETR/HGNetV2 源码。`source_sha256.json` 记录逐文件 SHA256（不包含其自身），`snapshot_manifest.json` 记录来源及缺失的可选证据；不打包模型权重或已有归档。完整源码快照生成后再次运行交付审计，再打包结果证据。

## 重新运行

每次自动创建独立结果目录，在项目根目录执行：

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/ustc-community-dfine-xlarge-coco'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

将入口最后输出的本次目录传给统一评分脚本：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

环境已登记在 `detection/ludongxiao/environment/model_environment.csv`，复用 `transformers-5.9.0-cpuvision`。本次物理 GPU 为 4，重新运行时选择空闲设备。

来源：[发布模型及固定文件](https://huggingface.co/ustc-community/dfine-xlarge-coco/tree/ea4f6be7350bbe3c199ec6febc74168346cb5a68)，以及上述隔离环境未修改的 Transformers 5.9.0 原生实现。原始发布配置与文件哈希保存在 `weights/`。
