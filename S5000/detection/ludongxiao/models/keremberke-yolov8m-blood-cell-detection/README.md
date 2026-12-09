# YOLOv8m 血细胞检测在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/keremberke-yolov8m-blood-cell-detection/weights/`。

```bash
bash detection/run-s5000.sh 'keremberke-yolov8m-blood-cell-detection' "$GPU" smoke
```

使用模型作者发布的 `best.pt`，修订为 `e6d64ad0e794babb9d2c99ae60d98c8692f73117`，SHA-256 为 `c1e9fe76abe7bc98607431d76eb82ea94bca868cee4a9102de742524a797aa97`。推理使用权重记录的 Ultralytics 8.0.23。 [原始权重](https://huggingface.co/keremberke/yolov8m-blood-cell-detection/blob/e6d64ad0e794babb9d2c99ae60d98c8692f73117/best.pt)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 63.370486% | 89.269019% | 16.347440 ms/张 |

复用 YOLOv5n 评测的完整 `valid` 划分，共 73 张 416×416 图像和 967 个框。类别按名称对应原始 ID，按顺序为血小板、红细胞、白细胞。已逐张核对 JPEG 与源归档字节。COCO 转换仅将标注记录 ID 加 1，图像 ID、类别 ID 和框坐标沿用原始值。 [固定版本数据集](https://huggingface.co/datasets/keremberke/blood-cell-object-detection/tree/d165b1842aea1598b21c0e19fa2a05a8bb418ace)

输入使用 640×640 LetterBox。MUSA FP32、batch=1、关闭 TF32，首图预热 20 次。逐图同步计时包含检测头解码，排除读图、预处理、传输、CPU NMS 和评分。按类别运行多标签 NMS，置信度下限 0.001、IoU 0.65、每图最多保留 300 框。评分由项目的 `detection/evaluate.py` 按统一 COCO bbox 口径计算，`maxDets=[1,10,100]`。

前 5 张图的 CPU 和 MUSA 输出按类别匹配了 449 个框，`xywh` 坐标分量最大绝对差为 0.000259 像素。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/keremberke-yolov8m-blood-cell-detection'
bash "$model/run_validation.sh"
```

默认使用物理编号 4 的 S5000。运行目录作为脚本首个参数传入时，可在其后加 `--limit 5` 或 `--device cpu`。环境记录为 `ultralytics-8.0.23-cpuvision`，复用已有 MUSA 和 CPU torchvision 依赖。固定版本的 wheel 在 `sources/`，运行时将 Ultralytics 配置写入各自的评测目录。

[结果摘要](result/blood_cell_valid_20261204T092848_087356201Z/summary.txt) · [评分 JSON](result/blood_cell_valid_20261204T092848_087356201Z/standardized_detection/metrics.json) · [交付核验](result/blood_cell_valid_20261204T092848_087356201Z/delivery_audit.json)
