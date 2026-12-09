# YOLOv12-BoT-SORT-ReID 在 S5000 上的 Anti-UAV 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/wish44165-yolov12-bot-sort-reid/weights/`。

```bash
bash detection/run-s5000.sh 'wish44165-yolov12-bot-sort-reid' "$GPU" smoke
```

使用作者发布的 `MOT_yolov12n.pt` 和 `model_0016.pth`。模型权重修订为 `b10553fce1a9f116fd0605ac6e3d5fd6630e91c8`，检测代码来自作者仓库 `071fe7611eef373d503e87236c6a42ea613e6d0f` 的 Ultralytics 8.3.63 实现。 [原始权重](https://huggingface.co/wish44165/YOLOv12-BoT-SORT-ReID/tree/b10553fce1a9f116fd0605ac6e3d5fd6630e91c8) · [上游源码](https://github.com/wish44165/YOLOv12-BoT-SORT-ReID/tree/071fe7611eef373d503e87236c6a42ea613e6d0f)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 70.265587% | 97.624525% | 13.971668 ms/帧 |

评测使用作者发布的 Anti-UAV Challenge Track 3 `val`，修订为 `9ec1785ff7a322743777c2185304ae01eac79953`。30,337 张带标注文件的原图共 625,292 个框。转换到原图像素 `xywh` 时，825 个跨边界标注框裁到图像边界，另外 30 张没有对应标注文件的 JPEG 依照作者论文中的验证集范围排除。数据准备仅读取压缩包索引及完整 `val` 区段，通过 ZIP CRC 校验各提取文件。部署后复核了所有验证图像的 SHA-256。 [验证集](https://huggingface.co/datasets/wish44165/StrongBaseline_YOLOv12-BoT-SORT-ReID/tree/9ec1785ff7a322743777c2185304ae01eac79953) · [论文](https://openaccess.thecvf.com/content/CVPR2025W/Anti-UAV/html/Chen_Strong_Baseline_Multi-UAV_Tracking_via_YOLOv12_with_BoT-SORT-ReID_CVPRW_2025_paper.html)

使用 MUSA FP32、batch=1、关闭 TF32，输入最长边 1600，沿步幅做矩形填充。原始 YOLOv12 面积注意力的 qkv 布局由 PyTorch SDPA 在 MUSA 上执行。四张 S5000 各自处理一份验证分片，每份预热 20 次。耗时取 30,337 次同步检测前向的算术平均，包含检测头解码，排除读图、预处理、传输、CPU NMS、ReID 和评分。NMS 使用置信度下限 0.001、IoU 0.7 和每图 300 框上限，评分采用项目统一 COCO bbox 协议，每图取至多 100 个框。前 5 帧的 CPU 和 MUSA 检测结果共匹配 294 个框，坐标分量最大绝对差为 0.000122 像素。

FastReID 使用作者公开样例的一处标注区域单独验证，S5000 FP32 生成 2,048 维嵌入并通过 CPU 对照。Track 3 公开测试标注只覆盖首帧，据此无法核算整段序列的 MOTA。 [官方评测说明](https://codalab.lisn.upsaclay.fr/competitions/21806)

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/wish44165-yolov12-bot-sort-reid'
bash "$model/run_validation.sh"
```

脚本默认用物理编号 4–7 的 S5000。已有的逐帧结果也可以通过项目的 `detection/evaluate.py --run-dir` 重新评分。模型依赖登记在 `detection/ludongxiao/environment/model_environment.csv`，检测运行复用项目已有的 MUSA 环境和 `ultralytics-8.3.228-cpuvision` 依赖层。

[结果摘要](result/track3_val_20261204T091316_390603545Z/summary.txt) · [评分 JSON](result/track3_val_20261204T091316_390603545Z/standardized_detection/metrics.json) · [验证集和计时核验](result/track3_val_20261204T091316_390603545Z/validation_audit.json) · [ReID 前向核验](result/track3_val_20261204T091316_390603545Z/reid_checkpoint_smoke.json)
