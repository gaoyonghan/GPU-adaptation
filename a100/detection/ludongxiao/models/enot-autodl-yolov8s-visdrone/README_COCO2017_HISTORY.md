# ENOT-AutoDL/yolov8s_visdrone：S5000 部署

已采用作者验证示例指定的 **ENOT x2** 原始权重，在 COCO2017 val2017 的全部 **5000 张图**上完成推理和统一评分。指标限定为 **car、bus、truck 三类**，AP 对这三类及规定 IoU 阈值取平均。

| 三类 AP | 三类 AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 5.193710% | 9.017416% | 7.804267 |

完整 5000 张图片参与预测、计时和评分，包括所有负图。对应原始标注共 2632 个框：car 1932、bus 285、truck 415，分布于 707 张正图。仅选择类别，对应 annotation 的 ID、bbox、area、iscrowd 和所有原始图像记录均保持不变。

## 模型与协议

权重为 `enot_neural_architecture_selection_x2/weights/best.pt`，revision `13f271161b7722569d28e17dd2797f4a4f574fc9`，SHA256 `53910cdfafd0065503ffeafdd41a1acecf892551d0ab971cfc2cb869836a4558`。保留原始 ENOT 架构选择后的网络和参数，采用权重所记录的 Ultralytics **8.0.199**。在 CPU FP32 执行原版 Conv+BN 推理融合后移入 MUSA；未替换为未压缩的 baseline，未重新训练或量化。

输入为 928×928 LetterBox（auto=False、保持比例、stride32），BGR→RGB、CHW、FP32 /255。batch=1，关闭 TF32，真实首图预热20次并排除。累计同步前向 39.021337328 秒、实际计时5000张。计时包括原版模型前向和 Detect 解码，排除读图、预处理、传输、CPU NMS、评分与保存。

原生 CPU NMS 在完整10类输出上执行：conf=0.001、IoU=0.7、multi_label=True、max_det=300，再选择明确对应的三类：源 label3 car→COCO3，label8 bus→COCO6，label5 truck→COCO8。其他源类别不参与当前三类评分。本次未进行 pedestrian/people 合并、van 跨类归并或骑乘目标框的额外映射。

评分使用未修改的统一 `detection/evaluate.py`，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox：IoU0.50～0.95、步长0.05、101 recall点、maxDets=[1,10,100]。

## 本次结果

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/enot-autodl-yolov8s-visdrone`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/enot-autodl-yolov8s-visdrone/result/coco2017_val_20261124T072401_256296Z/summary.txt'
```

结果位于 `result/coco2017_val_20261124T072401_256296Z/`，保存 `run.json`、`model_info.json`、`predictions.json`、`forward_timings.csv`、标准评分 bundle、`summary.txt` 和 `delivery_audit.json`。`result/runtime_validation.json` 保存三张真实图的 CPU/MUSA FP32 对照，均已通过。交付核验确认全5000图覆盖、对应官方2632个框逐条保持、类别映射与逐图计时汇总正确，以及评分脚本未变。

## 重新运行

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ldx/models/enot-autodl-yolov8s-visdrone'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

每次自动创建独立结果目录，将入口最后输出的目录传给统一评分：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

环境登记于 `detection/ldx/environment/model_environment.csv`，采用新建的 `ultralytics-8.0.199-cpuvision` 隔离环境。官方 wheel SHA256 和 CPU 原生 NMS 检查保存在该环境的 profile/verification 记录；基础 PyTorch/MUSA 及其他旧环境保持原样。依赖清单为 `environment/ultralytics-8.0.199-cpuvision.txt`。GPU4 为本次使用的物理卡，重跑时选择空闲设备。

## 来源

- [模型和作者验证示例](https://huggingface.co/ENOT-AutoDL/yolov8s_visdrone/tree/13f271161b7722569d28e17dd2797f4a4f574fc9)
- [VisDrone 官方类别](https://github.com/VisDrone/VisDrone2018-DET-toolkit/blob/master/README.md)
