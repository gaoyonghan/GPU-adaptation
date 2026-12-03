# dronefreak/visdrone-yolov8s：S5000 部署

已用作者原始 `best.pt` 在 COCO2017 val2017 的全部 **5000 张图**上完成推理及统一评分。指标范围固定为 **car、bus、truck 三类**，所有负图保留；AP 对这三类及规定 IoU 阈值取平均。

| 三类 AP | 三类 AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 5.774924% | 9.544889% | 11.816192 |

原始对应标注共2632个框：car1932、bus285、truck415，分布于707张正图。完整5000张图参与预测、计时和评分；仅选择类别，原 image 记录和对应 annotation 的ID、bbox、area、iscrowd保持原样。

## 模型与推理协议

固定发布 revision `1aca1d6caa332a2f0f797bb1cdbf8b9aa9af9a9e`，权重 SHA256 `29dae68ac5028cedac1f396333ac89cd9c74232691155243d70d9a1c16cdb24e`。使用 checkpoint 记录的 Ultralytics **8.4.155**，完整保留原始11类网络结构。原始融合前参数为 11139857 个。采用原版 CPU FP32 Conv+BN 推理融合后移入 MUSA，未训练、量化或替换权重。

当前发布权重训练输入为 **1280**，因此本次采用1280×1280等比例 LetterBox（auto=False、stride32）、BGR→RGB、CHW、FP32 /255。batch=1，卷积和矩阵乘法TF32关闭。

CPU原生NMS先处理完整11类输出，按作者配置使用 IoU=0.7、max_det=500，AP置信度下限0.001、multi_label=True；之后才保留三类：模型class3 car→COCO3，class8 bus→COCO6，class5 truck→COCO8。其他源类别不参与本次三类指标。

真实首图预热20次并排除，逐图同步GPU计时。累计前向 59.080960222 秒，实际计时5000张。计时包括原版模型前向及Detect/DFL解码，排除读图、预处理、传输、CPU NMS、评分与保存。

统一 `detection/evaluate.py` 保持原样，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox 使用 IoU0.50～0.95、步长0.05、101 recall点、maxDets=[1,10,100]。

## 本次结果

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/dronefreak-visdrone-yolov8s`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/dronefreak-visdrone-yolov8s/result/coco2017_val_20261124T134035_143722Z/summary.txt'
```

结果在 `result/coco2017_val_20261124T134035_143722Z/`，保存 `run.json`、`model_info.json`、`forward_timings.csv`、`predictions.json`、标准评分 bundle、`summary.txt` 和 `delivery_audit.json`。`result/runtime_validation.json` 保存三张真实图的CPU/MUSA FP32输出对照，均通过；交付核验确认5000图覆盖、2632个原始标注逐条保持、三类映射和计时汇总正确、评分脚本未变。

## 重新运行

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ldx/models/dronefreak-visdrone-yolov8s'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

每次自动创建独立结果目录，将入口最后输出的目录传给统一评分：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

环境登记在 `detection/ldx/environment/model_environment.csv`，采用新建的 `ultralytics-8.4.155-cpuvision` 隔离配置与对应requirements清单。基础PyTorch/MUSA及旧环境未替换。GPU4为本次物理卡，重跑时选择空闲设备。

来源：[作者模型](https://huggingface.co/dronefreak/visdrone-yolov8s/tree/1aca1d6caa332a2f0f797bb1cdbf8b9aa9af9a9e)、[原始1280训练参数](https://huggingface.co/dronefreak/visdrone-yolov8s/blob/1aca1d6caa332a2f0f797bb1cdbf8b9aa9af9a9e/args.yaml)。
