# uisikdag/yolo-v8-football-players-detection：S5000原始来源验证集重跑

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/uisikdag-football-players-detection/weights/`。

```bash
bash detection/run-s5000.sh 'uisikdag-football-players-detection' "$GPU" smoke
```

已完成 **Roboflow / football-players-detection v1 / valid，完整38张、905个GT、原生4类** 的推理及统一检测评分。

| 指标 | 结果 |
|---|---:|
| AP（IoU0.50:0.95） | 53.626302% |
| AP50 | 76.398400% |
| 平均纯前向耗时 | 9.691245 ms/张 |
| 累计纯前向 | 0.368267 秒 |

明确的数据集名称、原始来源核对依据、版本、划分、类别、哈希和许可见 [DATASETS.md](DATASETS.md)。四类ball、goalkeeper、player、referee分别评分，未合并为person，未使用COCO2017。

## 配置与核验

2026-11-27，MTT S5000物理GPU4。保留发布者原始best.pt，SHA256 `844e9ad1ebafbd0c07f066e45aa87d9b87595dd9092dfee9cac3b10a6a5fa730`，固定revision `01c4d0e18813ac75a2c73cc35145bc240af85342`。
原始YOLOv8s四类模型，Ultralytics推理8.0.25（训练8.0.20），CPU FP32 Conv+BN融合后移入MUSA。FP32、batch1、800×800、TF32关闭；原生LetterBox与四类class-aware NMS：conf0.001、IoU0.7、max_det300、multi_label=True，不作额外NMS或角色合并。

用本验证集前3张真实图比较CPU/MUSA的原始输出，通过既定门槛：框atol1e-3/rtol1e-4，分数atol1e-4/rtol1e-3。此检查不声称完整38张的CPU/MUSA AP完全相同。
首张预热20次不计时，每张前后同步MUSA计纯前向，含Detect/DFL解码，排除读图、CPU预处理、传输、CPU NMS、评分及保存。38个逐图时长求和核验通过。
统一 `detection/evaluate.py` 未改，SHA256 `0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10`；COCOeval bbox协议IoU0.50～0.95、101recall点、maxDets=[1,10,100]，数据为原始足球验证集。

## 文件与位置

- 结果：`result/original_football_20261127T063043_684184Z/roboflow-football-players-detection-v1_valid/`
- S5000模型：`/home/ecs-user/model inference for GPU adaptation/detection/ludongxiao/models/uisikdag-football-players-detection`
- S5000数据：`/home/ecs-user/model inference for GPU adaptation/dataset/roboflow-football-players-detection-v1`
- 桶内模型/结果：`s3://shenligong/model inference for GPU adaptation/detection/ludongxiao/models/uisikdag-football-players-detection/`
- 桶内数据：`s3://shenligong/model inference for GPU adaptation/dataset/roboflow-football-players-detection-v1/`

结果包括预测、逐图计时、原生四类评分、runtime_validation.json、delivery_audit.json及源码/数据配置快照。旧COCO二类跨域结果保留，历史说明见 [README_COCO2017_HISTORY.md](README_COCO2017_HISTORY.md)。

## 复现

```bash
cd '/home/ecs-user/model inference for GPU adaptation'
model='detection/ludongxiao/models/uisikdag-football-players-detection'
MUSA_VISIBLE_DEVICES=4 python3 "$model/inference_original.py" --splits valid
```

发布仓库未给出完整原训练数据URL；来源匹配的证据与限制详见数据说明。
