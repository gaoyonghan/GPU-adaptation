# uisikdag/yolo-v8-football-players-detection：S5000 部署与 COCO 二类跨域投影评测

已用发布者原始 `best.pt` 在 S5000 上完成 COCO2017 val2017 的全部 **5000张图**推理和统一评分。下表指标仅为 **person、sports ball 二类跨域投影 AP**，不能解释为模型原始四类 AP 或 COCO80 AP。

| 二类跨域投影 AP | 二类跨域投影 AP50 | 平均纯前向耗时（ms/张） |
|---:|---:|---:|
| 0.663148% | 1.177025% | 9.676028 |

## 评测范围与类别映射

完整保留原始四类模型输出和网络结构，仅将原生后处理的结果按下表投影为COCO类别。

| 模型类别ID | 原始名称 | COCO类别ID | COCO类别 |
|---:|---|---:|---|
|0|ball|37|sports ball|
|1|goalkeeper|1|person|
|2|player|1|person|
|3|referee|1|person|

COCO原始对应标注共 **11267个框**：person11004、sports ball263，分布于 2703 张正图。全部5000张图均参与推理、计时和评分，包括两类均不存在的负图。只选择类别，官方全部 image 记录和相应 annotation 的ID、bbox、area、iscrowd均保持原样。COCO中其他场景的人物及其他运动球也完整保留；因此该指标衡量足球专用模型在COCO两类上的跨域表现，并非仅评足球比赛图片。

## 原始权重与运行环境

固定发布 revision `01c4d0e18813ac75a2c73cc35145bc240af85342`，原始 `best.pt` SHA256 `844e9ad1ebafbd0c07f066e45aa87d9b87595dd9092dfee9cac3b10a6a5fa730`，文件22494328字节。安全加载后确认实际标签为ball、goalkeeper、player、referee，checkpoint记录训练版本为 **Ultralytics8.0.20**、训练输入800。发布者 `config.json` 推荐推理版本为 **Ultralytics8.0.25**，本次沿用该版本，并分别记录训练及推理版本。

没有训练、量化或替换权重；按明确扫描的类型白名单以 `weights_only=True` 加载。使用原版CPU FP32 Conv+BN推理融合后移入MUSA。融合前原始参数量为 11137148。隔离环境配置 `ultralytics-8.0.25-cpuvision` 已登记在 `detection/ldx/environment/model_environment.csv`，基础PyTorch/torch_musa环境未替换。

## 输入、后处理与计时

输入为800×800等比例LetterBox，auto=False、stride32，BGR→RGB、CHW、FP32 /255。batch=1，卷积和矩阵乘法TF32关闭。

先在CPU对完整原始四类输出执行该版本原生、类别区分的NMS：AP置信度下限0.001、IoU0.7、max_det300、multi_label=True、agnostic=False。之后才按上述4→2映射转换类别；**映射后不额外NMS、不重新归一化分数**。原始预测框缩放至原图像素坐标，再转换为COCO xywh格式。

真实首图预热20次并排除，逐图同步GPU计时。累计前向 48.380138571 秒，实际计时5000张，均值 9.676028 ms/张。计时包含原始模型前向及Detect/DFL解码，排除读图、预处理、数据传输、CPU NMS、类别映射、评分和保存。

统一 `detection/evaluate.py` 未修改，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox使用IoU0.50～0.95、步长0.05、101 recall点、maxDets=[1,10,100]；AP对本次两个COCO类别及规定IoU阈值取平均。

## 结果与核验

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/uisikdag-football-players-detection`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/uisikdag-football-players-detection/result/coco2017_val_20261124T235211_355251Z/summary.txt'
```

本次结果保存于 `result/coco2017_val_20261124T235211_355251Z/`，包含 `run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、标准评分bundle、`summary.txt` 和 `delivery_audit.json`。审计确认5000图覆盖、11267条原始标注保持、映射及NMS协议、计时求和、输入/输出/协议哈希、原始权重及统一评分脚本哈希均正确。

`result/runtime_validation.json` 保存三张真实COCO图的CPU/MUSA FP32原始输出对照，均通过。`evaluation_sources/` 保存本次入口、适配器、验证及审计代码、原始配置和文件清单、评分脚本、官方来源文档以及可用的隔离环境证据。逐文件哈希保存于 `source_sha256.json`。

## 重新运行

每次自动创建独立结果目录，在项目根目录执行：

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ldx/models/uisikdag-football-players-detection'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

将入口最后输出的本次结果目录传给统一评分脚本：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

本次物理GPU为 4；重新运行时选择空闲设备。

来源：[固定版本模型](https://huggingface.co/uisikdag/yolo-v8-football-players-detection/tree/01c4d0e18813ac75a2c73cc35145bc240af85342)、[作者四类说明](https://huggingface.co/uisikdag/yolo-v8-football-players-detection/blob/01c4d0e18813ac75a2c73cc35145bc240af85342/README.md)、[作者800输入及推理版本配置](https://huggingface.co/uisikdag/yolo-v8-football-players-detection/blob/01c4d0e18813ac75a2c73cc35145bc240af85342/config.json)。
