# TahaDouaji DETR 表格检测在 S5000 上的 cTDaR 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/tahadouaji-detr-doc-table-detection/weights/`。

```bash
bash detection/run-s5000.sh 'tahadouaji-detr-doc-table-detection' "$GPU" smoke
```

使用 `TahaDouaji/detr-doc-table-detection` 发布的 DETR ResNet-50 检查点和预处理配置。权重 SHA-256 为 `3ff889d5b3492bc510eaf4611cb9c7cb748be365b285689c961fd67413ba8acd`。 [模型与固定修订](https://huggingface.co/TahaDouaji/detr-doc-table-detection/tree/14ed1f62a7b71629c187634e565d7abe3273b2c6)

数据集为 **ICDAR 2019 Competition on Table Detection and Recognition（cTDaR）Track A 官方测试集**，包含 199 页历史文档和 240 页现代文档，共 439 页、715 个表格标注。模型卡提到用 ICDAR2019 训练，未披露具体拆分。 [竞赛官方数据](https://zenodo.org/records/3239032) · [模型卡](https://huggingface.co/TahaDouaji/detr-doc-table-detection#training-data)

| AP（IoU 0.50–0.95） | AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 65.642670% | 79.416594% | 26.733272 ms/页 |

标注框取 XML 表格多边形的外接矩形。检查点的输出标签 0、1 均为 `table`，在评分时统一映射为一个类别。评测保留原生 DETR 解码的 100 个查询结果。项目使用 COCO bbox 协议计算 AP（IoU 0.50–0.95）和 AP50，竞赛榜单采用加权 F1。 [竞赛评分](https://cndplab-founder.github.io/cTDaR2019/results.html)

使用原始图像处理配置等比例缩放，短边目标 800 像素，长边上限 1,333 像素。S5000 使用 MUSA FP32、batch=1、Transformers 4.51.3 和 eager attention，关闭 TF32。Frozen BatchNorm 使用检查点中的统计量，训练计数由加载器忽略。预热 20 次后，对每页模型前向同步计时。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/tahadouaji-detr-doc-table-detection'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 5 的 S5000，可通过 `S5000_GPUS` 指定设备。官方图像与 XML 归档在数据盘 `dataset/icdar2019_ctdar_tracka_test/archives`。脚本按 XML 文件名匹配全部 JPEG、PNG 和 TIFF 原图，并构建 COCO 框标注。运行目录内保存逐页计时、预测框和指标。

[结果摘要](result/icdar2019_ctdar_tracka_test_20261205T022229_481457773Z/summary.txt) · [评分 JSON](result/icdar2019_ctdar_tracka_test_20261205T022229_481457773Z/standardized_detection/metrics.json) · [逐页计时](result/icdar2019_ctdar_tracka_test_20261205T022229_481457773Z/forward_timings.csv) · [交付核验](result/icdar2019_ctdar_tracka_test_20261205T022229_481457773Z/delivery_audit.json)
