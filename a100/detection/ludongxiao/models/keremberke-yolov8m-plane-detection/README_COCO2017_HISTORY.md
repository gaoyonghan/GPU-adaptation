# keremberke/yolov8m-plane-detection：S5000 部署

已在 S5000 上对 COCO2017 val2017 的全部 **5000 张图**完成推理与统一评分。模型只检测飞机：`0: planes` 映射官方 COCO `5: airplane`。以下 AP 为**飞机单类**指标，评分保留所有负图，标注包含 143 个原始框、97 张正图。

| AP | AP50 | 平均前向推理时间（ms/张） |
|---:|---:|---:|
| 1.167987% | 2.441333% | 16.362959 |

本次累计同步前向 81.814793073 秒，实际计时 5000 张。FP32、batch=1、640×640 LetterBox，关闭 TF32；先用真实首图预热 20 次并排除。计时包括原版模型前向和检测头解码，排除读图、预处理、传输、CPU NMS、评分与保存。

使用发布者原始 best.pt，固定 revision `dd34d08131f75993683f8c464ebb9cb94a68e076`，SHA256 `72e16d378a34b07487dafa423598b4e843e876cdf20d94e0ef8300e132ca7d0b`。采用作者指定 Ultralytics 8.0.21，在 CPU FP32 执行原版 Conv+BN 推理融合后移入 MUSA。原始权重文件保持不变。

预处理为 640×640 等比例 LetterBox（auto=False、stride=32）、BGR→RGB、CHW、FP32 /255。原生 CPU NMS 使用 conf=0.001、IoU=0.7、最多 300 个检出框；低阈值用于 AP 排序曲线。COCOeval bbox 使用 IoU0.50～0.95、步长0.05、maxDets=[1,10,100]。`evaluate.py` 保持原样，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`。

COCO 官方原始 annotation 仅筛选 category 5；对应图像与 annotation 的 ID、bbox、area、iscrowd 均保持原样。没有筛选图片或替换数据集。作者模型卡的 0.995 mAP50 来自其原始 plane-detection 验证集，不能作为本次 COCO 成绩。

## 本次结果

服务器模型目录：`/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/keremberke-yolov8m-plane-detection`。

```bash
cat '/home/ecs-user/model inference for GPU adaptation/detection/ldx/models/keremberke-yolov8m-plane-detection/result/coco2017_val_20261124T061511_399827Z/summary.txt'
```

结果子目录：`result/coco2017_val_20261124T061511_399827Z/`，保存 `run.json`、`model_info.json`、逐图 `forward_timings.csv`、原始 `predictions.json`、标准评分 bundle、`summary.txt` 和 `delivery_audit.json`。`result/runtime_validation.json` 保存三张真实 COCO 图片的 CPU/MUSA FP32 数值对照，已通过。交付核验确认 5000 张完整覆盖、官方 143 个框逐条保持、预测类别均为5、逐图计时汇总一致且统一评分脚本未变。

## 重新运行

从项目根目录启动；每次自动创建独立结果目录：

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ldx/models/keremberke-yolov8m-plane-detection'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference.py"
```

将入口最后输出的目录传给统一评分脚本：

```bash
LD_LIBRARY_PATH='../workspace/shared/miniconda3/envs/ludongxiao_musa/lib:../workspace/shared/miniconda3/lib:/usr/local/musa/lib' \
  ../workspace/shared/miniconda3/envs/ludongxiao_musa/bin/python3.10 \
  detection/evaluate.py --run-dir '这里填写本次运行目录'
```

环境登记在 `detection/ldx/environment/model_environment.csv`，复用 `ultralytics-8.0.21` 环境清单与已有运行依赖，无须重新安装。GPU 4 为本次使用的物理卡；重新运行时应选择空闲设备。

## 来源

- [发布模型](https://huggingface.co/keremberke/yolov8m-plane-detection/tree/dd34d08131f75993683f8c464ebb9cb94a68e076)
- [作者的飞机类别说明](https://huggingface.co/datasets/keremberke/plane-detection/blob/main/README.dataset.txt)
