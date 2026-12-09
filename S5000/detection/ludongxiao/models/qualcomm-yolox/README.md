# qualcomm/Yolo-X：S5000 部署

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/qualcomm-yolox/weights/`。

```bash
bash detection/run-s5000.sh 'qualcomm-yolox' "$GPU" smoke
```

已完成 **COCO2017 val2017 全部5000张图、80个类别和36781条官方实例标注**的推理及统一评分。

| AP | AP50 | 平均纯前向耗时（ms/张） |
|---:|---:|---:|
| 36.518007% | 53.172919% | 8.295397 |

累计同步前向 **41.476984091秒**，实际计时5000张。FP32、batch=1、640×640，卷积和矩阵乘法TF32关闭。首张真实图片预热20次并排除；每张图的输入在计时前传入GPU，前向前后同步GPU。计时包含原图中的像素倍率转换、检测头、框解码和分数/类别计算，排除读图、CPU预处理、传输、CPU NMS、原图坐标还原、评分和保存。

## 原始发布资产与执行后端

使用作者在 Hugging Face `qualcomm/Yolo-X` 固定 revision **`ee194743da0c674a9bc7b053b5eff4f4e01ff4a9`** 中链接的 Qualcomm AI Hub **release0.67.0 Universal ONNX float** 预导出资产，实际模型是 **YOLOX-S（Small）**。没有换用其他来源的YOLOX权重、QNN专用二进制、FP16或量化变体。公开下载不需要托管设备账户。

原始资产完整保存于服务器 `weights/yolox-onnx-float/`：

| 文件 | 字节数 | SHA256 |
|---|---:|---|
| `yolox_onnx/yolox.onnx` | 836875 | `4b2ed609fe0149b98e13ac0540a45dd295ff27c2e875cd72737819e59a665a19` |
| `yolox_onnx/yolox.data` | 35936000 | `ad547cab56fc4945295bea8e583f463af6f7b395f2c7de44284effcff774f40c` |

原始zip为33419869字节，SHA256 `e15eee8f705124697ecacdc7de42ff790c6f76ed71328897008389d120e79682`；80类 `labels.txt`、原始 `metadata.json` 及所有文件哈希保存在 `weights/source_manifest.json`，下载来源保存在 `sources/asset_download.json`。

**实际执行方式是原始ONNX图和外部initializer张量的PyTorch/MUSA适配，不是Qualcomm QNN，也不是ONNX Runtime MUSA EP。** 原图为IR10、opset21，包含295个节点、190个initializer（其中102个外部数据块）、17类标准ONNX算子。静态形状、轴、切片参数在加载时解析；前向按原始节点顺序在输入设备张量上计算，没有显式的运行时CPU算子回退。原图及外部权重没有重新导出或替换。实现为 `inference/graph_runtime.py`，原图结构和实际后端记录在 `model_info.json`。

## 原生输入、输出及统一AP设置

输入遵循 Qualcomm AI Hub v0.67.0 的COCO数据流程：PIL读取后转 **RGB**，转CPU FP32 tensor并除255；以 `scale=min(640/H,640/W)` 等比例缩放，目标高宽分别向下取整；使用CPU `torch.nn.functional.interpolate(mode='bilinear',align_corners=False,antialias=False)`，左右及上下居中补0到640×640（左/上取剩余尺寸的一半向下取整）。输入为 `[1,3,640,640]`，范围0～1。图内原有首个Mul把输入乘255；保留该操作，不额外翻转RGB/BGR通道。

原图直接输出输入640像素空间的xyxy `boxes[1,8400,4]`、`scores[1,8400]` 和 `class_idx[1,8400]`。score是原图计算的objectness sigmoid乘最大类别sigmoid，class_idx为原始ArgMax结果并cast到uint8；没有新增sigmoid、分数归一化或多标签展开。80个原始标签按序与官方COCO类别名逐项一致，label0～79映射至对应的稀疏COCO category ID。

图外使用原生 **CPU TorchVision class-aware batched NMS，IoU=0.7**；**为当前统一AP评测将置信度下限设为0.001**。这项AP配置覆盖官方QAI evaluator的默认0.25和示例app的默认0.45，不能将本次阈值称为作者默认设置。NMS后没有额外max_det截断；正式COCO评分继续使用maxDets=[1,10,100]。

坐标还原先减去居中的整数left/top padding，再除同一原始scale，保留作者的单侧边界限制：x1/y1下界为0、x2/y2上界为原图宽高。通用输出器按原图像素保存xywh，并排除非正面积框。完整5000张图及其负图都保留。

## 验证、评分及证据

ONNX Runtime **1.22.1 CPUExecutionProvider** 仅作原始ONNX数值参考，ONNX版本 **1.18.0**。三张固定真实COCO图139、39769、289594使用完全相同的预处理张量，对比原始ORT CPU、图适配器Torch CPU、MUSA输出。全部8400个锚点按原始顺序比较：raw框atol0.05输入像素/rtol1e-4，raw分数atol1e-4/rtol1e-3；任一后端score≥0.001的锚点类别必须相同，两端均低于阈值的类别变化单独记录。

三后端分别经过同一CPU NMS和原图坐标还原后，要求每个COCO类别的框数相同，并在类别内做Hungarian配对；最终框atol0.1原图像素/rtol1e-4，最终分数atol1e-4/rtol1e-3。结果均通过，具体误差、低分变化、配对及版本证据见 `result/runtime_validation.json`。这是三张图在记录门槛下的输出核验，不声称bit-exact，也不证明5000张图的CPU/MUSA AP相同。若此前有失败尝试，相关日志及原始输出仍随结果保留。

统一 `detection/evaluate.py` 保持原样，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox使用IoU0.50～0.95、步长0.05、101个recall点和maxDets=[1,10,100]。交付审计确认5000图完整覆盖、全部80类/36781条原始标注保持、原资产哈希、评分协议和指标一致性、逐图计时精确求和及评分脚本未变。

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/qualcomm-yolox`。本次运行目录：`result/coco2017_val_20261125T014808_300283Z/`，保存 `summary.txt`、`run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、`standardized_detection/`、`evaluation_summary.json`、`delivery_audit.json` 以及 `evaluation_sources/`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/qualcomm-yolox/result/coco2017_val_20261125T014808_300283Z/summary.txt'
```

`evaluation_sources/` 包含本次推理/验证/审计代码、原资产metadata/labels/manifest、官方来源文档及QAI源码、未改评分脚本、单模型环境登记/requirements及可用运行时Python源码；权重onnx/data和已有归档不重复打包入源码快照。逐文件SHA256见 `source_sha256.json`，来源及缺失可选证据见 `snapshot_manifest.json`；完成快照后再次运行完整审计。

## 重新运行

环境登记在 `detection/ludongxiao/environment/model_environment.csv`，采用 `onnx-1.18.0-ort-1.22.1-cpuvision` profile，基础PyTorch/MUSA保持原有环境。本次为物理GPU4，重跑时选择空闲设备。

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/qualcomm-yolox'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

入口每次创建新目录，将其最后输出的本次目录传给统一评分：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

来源：[固定HF模型卡](https://huggingface.co/qualcomm/Yolo-X/tree/ee194743da0c674a9bc7b053b5eff4f4e01ff4a9)、[官方release资产](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yolox/releases/v0.67.0/yolox-onnx-float.zip)、[QAI v0.67.0模型实现](https://github.com/qualcomm/ai-hub-models/tree/v0.67.0/src/qai_hub_models/models/yolox)。
