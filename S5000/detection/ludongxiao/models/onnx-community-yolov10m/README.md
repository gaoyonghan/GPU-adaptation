# onnx-community/yolov10m：S5000 部署

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/onnx-community-yolov10m/weights/`。

```bash
bash detection/run-s5000.sh 'onnx-community-yolov10m' "$GPU" smoke
```

已对 **COCO2017 val2017 全部5000张图、80个类别和36781条官方标注**完成原始 FP32 ONNX 模型的 S5000 推理和统一评分。

| AP | AP50 | 平均纯前向耗时（ms/张） |
|---:|---:|---:|
| 50.688076% | 67.635636% | 14.357231 |

累计同步前向 **71.786152868秒**，实际计时5000张。FP32、batch=1，卷积及矩阵乘法TF32关闭。用真实首图预热20次并排除；每张图在输入传入GPU后、前向前后同步计时。计时包含图中预测头和TopK解码，排除读图、CPU预处理、传输、CPU坐标还原、评分与保存。

## 原始权重与实际执行后端

使用发布者原始未量化 **`onnx/model.onnx`**，61659339字节，固定 revision `ccbc5b387ba1bf7352fdd75c6fc2fec4220d6486`，SHA256 `89b526498a6d55f869a6ab52e3a2eb20ad45b3711c1f7de3dd9ca0b399dfd6d7`。没有换用其他YOLO权重，也没有训练、量化或更换FP16/INT8变体。原始配置与预处理配置的哈希一起保存于 `weights/source_manifest.json`。

**实际执行方式是把这份固定ONNX图的原始节点和initializer张量，在PyTorch中以MUSA设备张量执行；不是ONNX Runtime MUSA EP。** 原始图包含422节点、257个initializer、22类算子、opset13。模型前向的浮点运算在MUSA执行，只有静态形状/轴/repeat等常量在构造时预解析，没有前向期间的CPU算子回退。执行代码保存在 `inference/graph_runtime.py`，图摘要与后端说明保存在 `model_info.json`。

当前MUSA后端不支持此处的int64 TopK，因此采用GPU上的 **`stable_argsort`** 实现同等TopK语义：按原始分数降序选择，精确同分时保留较小的原始索引优先。不向分数添加epsilon，不改变分数或同分规则。保留原始图内两阶段TopK300，不额外添加NMS、sigmoid或分数归一化。

ONNX Runtime **1.22.1 CPUExecutionProvider** 仅用于数值基准；ONNX版本 **1.18.0**。三张真实COCO图139、39769、289594使用完全相同的预处理FP32张量，对比原始ONNX Runtime CPU、图适配器Torch CPU和MUSA输出。全部300行按类别作为硬约束做Hungarian匹配，以消除TopK行重排影响；框比较atol=0.05输入像素、rtol=1e-4，分数比较atol=1e-4、rtol=1e-3，均通过。具体逐图最大误差、匹配和版本证据见 `result/runtime_validation.json`。

## 输入、输出与COCO评分

预处理按发布配置及Transformers.js 2.17.2对应规则执行，后端为 **Pillow RGB双线性resize / NumPy CPU**：保持比例将最长边缩放为640，尺寸取整规则在适配器中明确记录；RGB像素/255后转FP32，不做mean/std标准化；原图位于左上角，仅在右侧和底部补0到640×640。没有改成Ultralytics中心LetterBox或直接拉伸。

图输入 `[1,3,640,640]`，图输出 `[1,300,6]`，列为 `xmin,ymin,xmax,ymax,score,label_index`。原始标签0～79与官方COCO类别按category ID升序的名称逐项一致，并映射为对应稀疏COCO category ID。CPU把输入像素坐标按实际resize宽高还原到原图，预测以原像素xywh保存；置信度下限为0，仅排除零分数或无效非正面积框。最多保留原始300行；评分仍使用统一COCOeval的maxDets=[1,10,100]。

统一 `detection/evaluate.py` 保持原样，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox使用IoU0.50～0.95、步长0.05、101个recall点。完整官方图片记录、80类及36781条annotation保持原样。交付审计核验全部5000张图完整覆盖、预测和标注哈希、类别映射、逐图计时求和、指标一致性以及评分脚本未变。

## 结果与证据

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/onnx-community-yolov10m`。

本次结果：`result/coco2017_val_20261124T234829_447677Z/`，其中有 `summary.txt`、`run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、`standardized_detection/`、`evaluation_summary.json`、`delivery_audit.json` 和 `evaluation_sources/`。原始ONNX权重保留在服务器模型的 `weights/model.onnx`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/onnx-community-yolov10m/result/coco2017_val_20261124T234829_447677Z/summary.txt'
```

`evaluation_sources/` 保存本次入口和图适配代码、配置及原始文件清单、未修改评分脚本、官方资料和Transformers.js预处理实现、环境要求及可用运行时Python源码；`source_sha256.json` 记录逐文件SHA256。运行日志和三图验证记录随结果一同归档。

## 重新运行

环境在 `detection/ludongxiao/environment/model_environment.csv` 登记，复用 `blazeface` profile；基础PyTorch/torch_musa保持原环境。本次使用物理GPU4，重跑时选择空闲设备。

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/onnx-community-yolov10m'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

入口每次创建独立目录，将其最后输出的目录传给统一评分：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

来源：[发布模型及固定文件](https://huggingface.co/onnx-community/yolov10m/tree/ccbc5b387ba1bf7352fdd75c6fc2fec4220d6486)、[原始ONNX图](https://huggingface.co/onnx-community/yolov10m/blob/ccbc5b387ba1bf7352fdd75c6fc2fec4220d6486/onnx/model.onnx)、[发布预处理配置](https://huggingface.co/onnx-community/yolov10m/blob/ccbc5b387ba1bf7352fdd75c6fc2fec4220d6486/preprocessor_config.json)。
