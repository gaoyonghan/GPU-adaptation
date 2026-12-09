# ustc-community/dfine-small-coco：S5000 部署

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/ustc-community-dfine-small-coco/weights/`。

```bash
bash detection/run-s5000.sh 'ustc-community-dfine-small-coco' "$GPU" smoke
```

已在 S5000 上对 **COCO2017 val2017 的全部 5000 张图、80 个类别和 36781 条官方标注**完成推理及统一评分。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 48.514944% | 65.445597% | 21.222117 |

累计同步前向 106.110585082 秒，实际计时 5000 张。FP32、batch=1、640×640 输入，关闭 TF32。真实首图预热 20 次并排除；逐图同步计时包括原版模型前向与检测头解码，排除读图、CPU 预处理、传输、CPU 后处理、评分与保存。

使用发布者原始 `model.safetensors`，固定 revision `f79e65b5fbb33ceb9d3ebba042955d7410c608f8`，SHA256 `a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f`。原生 Transformers 5.9.0 `DFineForObjectDetection`，eager attention、默认可变形注意力为原版 PyTorch grid_sample 路径，无须自定义 CUDA 扩展。未训练、量化或替换权重，未修改原生模型源码。

使用原版 `RTDetrImageProcessor` 的 TorchVision CPU 后端：RGB、双线性直接 resize 至 640×640、/255，不做 mean/std 标准化、不填充。保留完整 300 queries，后处理为 sigmoid 后 query×80 类全局 top300，阈值0，无 NMS；将连续模型 label 0～79 按官方 COCO80 类顺序映射回原始稀疏 category ID，逐项核对六个名称别名。

评分使用未修改的统一 `detection/evaluate.py`，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox：IoU0.50～0.95、步长0.05、101 recall 点、maxDets=[1,10,100]。完整官方标注及全部图片记录保持原样，没有选择子集或替换数据集。

## 本次结果

服务器目录：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/ustc-community-dfine-small-coco`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/ustc-community-dfine-small-coco/result/coco2017_val_20261124T062806_865882Z/summary.txt'
```

结果位于 `result/coco2017_val_20261124T062806_865882Z/`：`run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、`standardized_detection/metrics.json`、`summary.txt` 和 `delivery_audit.json`。原始标注、预测、评分协议和对应 SHA256 均保存在标准 bundle。`result/runtime_validation.json` 保存三张真实图的 CPU/MUSA FP32 输出对照，全部通过。交付核验确认原始标注整体相等、5000 张图片完整覆盖、80 类映射正确、逐图计时汇总一致，以及评分脚本未变。

## 重新运行

每次自动创建独立结果目录，在项目根目录执行：

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/ustc-community-dfine-small-coco'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

将入口最后输出的本次目录传给统一评分脚本：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

环境已登记在 `detection/ludongxiao/environment/model_environment.csv`，复用 `transformers-5.9.0-cpuvision`。本次使用物理 GPU 4，重新运行时应选择空闲设备。

来源：[发布模型](https://huggingface.co/ustc-community/dfine-small-coco/tree/f79e65b5fbb33ceb9d3ebba042955d7410c608f8)，以及该环境未修改的 Transformers 原生实现。固定发布配置和文件哈希保存在 `weights/`。
