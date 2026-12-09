# yihong1120/Construction-Hazard-Detection：S5000 部署

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/yihong1120-construction-hazard-detection/weights/`。

```bash
bash detection/run-s5000.sh 'yihong1120-construction-hazard-detection' "$GPU" smoke
```

采用作者快速示例指定的 **YOLO26x PyTorch 原始权重**，已在 COCO2017 val2017 的全部 **5000 张图片**上完成推理及统一评分。模型 label5 `Person` 映射 COCO category1 `person`，以下 AP 均为 **person 单类**指标。

| person AP | person AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 33.918536% | 54.556785% | 30.764979 |

全部5000张图参与预测、计时及评分，包括无person标注的负图。对应官方 person 标注 11004 条、分布于 2693 张图。原始 image 记录及对应 annotation 的 ID、bbox、area、iscrowd 保持原样，仅选择 person 类。安全帽、口罩、背心、机械、泛 vehicle 等其他模型类别不参与这次 person 指标。

## 模型及推理协议

原始文件 `models/yolo26/pt/yolo26x.pt`，固定 revision `212ee245136b4e330f84b409f67f3d35eff59f42`，SHA256 `e3d8ee5ca7ff00bbb888ee28f997952fa371a9f2904702c678e0a809fb43ce2c`。checkpoint 记录训练版 Ultralytics **8.4.105**；本次采用作者发布评测使用的 **8.4.113** 原生运行库。原始参数在融合前为 58833978 个，未训练、量化或替换权重。

使用原版 CPU FP32 Conv+BN 推理融合，包含 YOLO26 原生的 one-to-many 头移除，再移入 MUSA。端到端 one-to-one 检测头在前向内部生成全11类的 top300 `[xyxy, score, class]` 输出，无额外 NMS。前向后在CPU按原版规则保留 score>0.001，再选择Person类并恢复原图坐标。

输入为640×640等比例 LetterBox（auto=False、stride32），BGR→RGB、CHW、FP32 /255。batch=1，卷积和矩阵乘法TF32关闭，真实首图预热20次并排除。累计同步前向 153.824896572 秒，实际计时5000张。计时包括原版模型前向、检测解码及top300选择，排除读图、预处理、输入输出传输、置信度/类别筛选、坐标还原、评分和保存。

统一 `detection/evaluate.py` 保持原样，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。COCOeval bbox 使用 IoU0.50～0.95、步长0.05、101 recall点、maxDets=[1,10,100]。

## 结果与验证

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/yihong1120-construction-hazard-detection`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/yihong1120-construction-hazard-detection/result/coco2017_val_20261124T074605_574373Z/summary.txt'
```

本次结果位于 `result/coco2017_val_20261124T074605_574373Z/`，包含 `run.json`、`model_info.json`、`predictions.json`、逐图 `forward_timings.csv`、标准评分 bundle、`summary.txt` 和 `delivery_audit.json`。

`result/runtime_validation.json` 保存三张真实COCO图片的CPU/MUSA FP32对照：比较原生one-to-one头在top300排序前的同索引密集框和分数，避免近似同分排序差异，全部通过。该额外密集输出检查仅用于验证。交付核验确认5000张完整覆盖、对应官方标注逐条保持、person映射及计时汇总正确、评分脚本未改变。

## 重新运行

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/yihong1120-construction-hazard-detection'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

每次创建独立结果目录，将入口最后输出的目录交给统一评分：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次结果目录'
```

已登记 `environment/model_environment.csv`，使用新建的 `ultralytics-8.4.113-cpuvision` 隔离环境和对应依赖清单；基础PyTorch/MUSA及旧环境未替换。GPU4为本次使用物理卡，重跑时选择空闲设备。

来源：[作者模型与快速示例](https://huggingface.co/yihong1120/Construction-Hazard-Detection/tree/212ee245136b4e330f84b409f67f3d35eff59f42)；[Person框用途](https://github.com/yihong1120/Construction-Hazard-Detection/blob/main/src/danger_detector.py)。
