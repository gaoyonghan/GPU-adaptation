# Davidsv/CourtSide-Computer-Vision-v1：S5000 部署与 COCO 二类跨域评测

已用发布者原始 `model.pt` 在 S5000 上完成 **COCO2017 val2017 全部5000张图**的推理及统一评分。以下仅为 **sports ball、tennis racket 二类跨域 AP**，不能解释为原始十类 AP 或 COCO80 AP。

| 二类跨域 AP | 二类跨域 AP50 | 平均纯前向耗时（ms/张） |
|---:|---:|---:|
| 1.195339% | 2.533035% | 6.019563 |

累计同步前向 **30.097813163秒**，实际计时5000张；FP32、batch=1、640×640，卷积及矩阵乘法TF32关闭。

## 评测范围与类别

模型原始十类为 racket、tennis_ball、bottom-dead-zone、court、left-doubles-alley、left-service-box、net、right-doubles-alley、right-service-box、top-dead-zone。完整保留原始网络及十类输出，先对全部十类执行原生后处理，再仅选取下表两类参与COCO评分。

| 模型类别ID | 原始名称 | COCO类别ID | COCO类别 | 原始GT框数 |
|---:|---|---:|---|---:|
| 0 | racket | 43 | tennis racket | 225 |
| 1 | tennis_ball | 37 | sports ball | 263 |

COCO类别 **43** 是tennis racket。两类合计 **488条原始标注**，分布在 **255张正图**；全部5000张图片记录和相应负图均保留。仅按类别选择原始标注，其annotation ID、image_id、bbox、area、iscrowd及其他字段保持原样。其他八个球场/区域/球网标签缺少对应COCO GT，仍参与原始十类NMS，之后过滤评分。COCO的sports ball包括其他运动球，完整保留其263个标注；因此本指标衡量网球专用模型在两类COCO目标上的跨域表现。

## 原始资产与环境

固定Hugging Face revision **`2c66f41b89ec4614f652f52c1c9593d0c00a5fad`**，原始 `model.pt` 为 **5488986字节**，SHA256 **`be98152dc5ddcf5552d2b71ae6480d2c6bcf360a1f2369e21b4dc66da442dfcb`**。`weights/source_manifest.json` 同时记录原始 `config.txt`、`requirements.txt` 的哈希。没有训练或量化权重；采用明确扫描的21种类型白名单，以 `weights_only=True` 加载原始checkpoint。

安全检查确认实际模型为 **YOLO11n、10类、融合前2591790个参数**，checkpoint训练版本和本次推理版本均为 **Ultralytics 8.3.228**，训练输入640。检查时工具环境的版本单独记录在 `sources/checkpoint_inspection.json`，不能视为本次推理版本。先在CPU按原生FP32 Conv+BN推理融合，再将模型传入MUSA。隔离profile **`ultralytics-8.3.228-cpuvision`** 登记于 `detection/ldx/environment/model_environment.csv`，基础PyTorch/torch_musa环境未替换。

## 输入、后处理及计时

输入采用Ultralytics原生640×640居中LetterBox，padding114，auto=False、scaleup=True、stride32；BGR转RGB、CHW、FP32除255，形状 `[1,3,640,640]`。原始Detect输出为 `[1,14,8400]`，包含4维框及原十类分数。

先在CPU对原始十类执行该版本原生class-aware NMS，**conf=0.001、IoU=0.7、max_det=300、multi_label=True、agnostic=False**，再恢复原图坐标并筛选两类。筛选后不额外NMS、不重新归一化分数，输出原图像素COCO xywh。**0.001/0.7是本次AP验证配置**，其中IoU0.7和max_det300在checkpoint中可核对；模型卡推荐的单图predict阈值是 **conf0.25、NMS IoU0.45**，两者不同。

首张真实图预热20次并排除，每张图的输入在计时前传入GPU，前向前后同步GPU。纯前向包含原始网络及Detect/DFL解码，排除读图、CPU预处理、设备传输、CPU NMS、类别筛选、评分和保存。累计前向 30.097813163 秒，均值 6.019563 ms/张，5000个逐图时长精确求和。

## 核验与交付证据

三张固定真实COCO图139、872、885使用相同预处理，对比CPU和MUSA的FP32原始 `[1,14,8400]` 输出；raw框atol0.05/rtol1e-4，raw分数atol1e-4/rtol1e-3，结果通过。具体比较项、数值误差、版本和门槛以 `result/runtime_validation.json` 为准。这仅证明三张图在记录门槛下的输出通过，不声称bit-exact或完整5000张CPU/MUSA AP相同。

统一 `detection/evaluate.py` 保持原样，SHA256 **`0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`**。COCOeval bbox采用IoU0.50～0.95、步长0.05、101个recall点、maxDets=[1,10,100]；仅对本次两个COCO类别取AP。交付审计确认5000图完整覆盖、488条原始标注及负图保持、两类映射、原十类NMS、原资产/协议/预测哈希、统一评分结果和逐图计时求和一致。

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/davidsv-courtside-computer-vision-v1`。本次运行目录：`result/coco2017_val_20261125T020602_601602Z/`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/davidsv-courtside-computer-vision-v1/result/coco2017_val_20261125T020602_601602Z/summary.txt'
```

运行目录保存 `run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、`standardized_detection/`、`evaluation_summary.json`、`delivery_audit.json` 和 `summary.txt`。`evaluation_sources/` 原子保存本次入口、适配器、验证/审计代码，原配置/manifest及检查元数据，官方模型资料，未改评分脚本，单模型环境CSV登记/requirements/profile元数据，以及可用的原版Ultralytics源码。逐文件哈希见 `source_sha256.json`，来源及缺失可选证据见 `snapshot_manifest.json`；原始模型权重和已有归档不放入源码快照。快照完成后再次完整审计，再打包结果。

## 重新运行

先重新执行三张真实COCO图的CPU/MUSA验证，再使用统一流水线。流水线检查 `result/runtime_validation.json` 中的通过记录后，创建独立结果目录，依次推理及统一评分；只有全部成功后才更新 `result/latest_run.json`。当前流水线在脚本内固定使用物理GPU4，运行前确认该卡可用；外部设置 `MUSA_VISIBLE_DEVICES` 不会覆盖它的设备配置。

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ldx/models/davidsv-courtside-computer-vision-v1'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference/validate_runtime.py"
python3 "$model/sources/run_pipeline.py"
```

流水线显示 `PIPELINE_COMPLETED` 后，再执行交付脚本。它从更新后的 `latest_run.json` 读取本次结果，完成审计、报告、源码快照和归档：

```bash
python3 "$model/sources/finalize_on_s5000.py"
```

来源：[固定版本模型](https://huggingface.co/Davidsv/CourtSide-Computer-Vision-v1/tree/2c66f41b89ec4614f652f52c1c9593d0c00a5fad)、[作者十类与predict配置说明](https://huggingface.co/Davidsv/CourtSide-Computer-Vision-v1/blob/2c66f41b89ec4614f652f52c1c9593d0c00a5fad/README.md)、[原始配置](https://huggingface.co/Davidsv/CourtSide-Computer-Vision-v1/blob/2c66f41b89ec4614f652f52c1c9593d0c00a5fad/config.txt)、[Ultralytics v8.3.228源码](https://github.com/ultralytics/ultralytics/tree/v8.3.228)。
