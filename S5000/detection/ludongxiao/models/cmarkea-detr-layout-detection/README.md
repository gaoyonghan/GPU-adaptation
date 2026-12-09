# cmarkea/detr-layout-detection 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/cmarkea-detr-layout-detection/weights/`。

```bash
bash detection/run-s5000.sh 'cmarkea-detr-layout-detection' "$GPU" smoke
```

使用原始 `DetrForSegmentation` 检查点，模型同时输出类别、框和掩码。 [固定模型版本](https://huggingface.co/cmarkea/detr-layout-detection/tree/b30837562d210bde4a3a0bb246133f4fdeb29fbe)

**IBM DocLayNet Core Dataset（人工标注的文档版面分割数据集）官方测试集 `test`** 包含 4,999 页、11 个版面类别和 66,531 个标注框。本次使用官方发布包 `DocLayNet_core.zip` 中的 `COCO/test.json` 和对应 PNG。 [官方数据集](https://github.com/DS4SD/DocLayNet)

配套论文的 KDD 正式标题为 *DocLayNet: A Large Human-Annotated Dataset for Document-Layout Segmentation*。模型卡在其选定的 500 页上发布了像素 F1、GIoU 和分类准确率。 [论文](https://doi.org/10.1145/3534678.3539043) · [模型卡评测](https://huggingface.co/cmarkea/detr-layout-detection#performance)

| 框 AP（IoU 0.50–0.95） | 框 AP50 | 前景宏平均像素 F1 | 平均前向耗时 |
|---:|---:|---:|---:|
| 48.411412% | 73.436010% | 78.037549% | 66.281106 ms/页 |

框使用 COCO bbox 协议。像素 F1 使用置信度 0.4、二值掩码阈值 0.5。同类掩码按像素取并集，再对 11 个前景类的 F1 取宏平均。MUSA FP32、batch=1，每个分片预热 20 次后逐页同步计量模型前向，计时包含掩码分支。

```bash
cd '/mnt/data/model inference for GPU adaptation'
S5000_GPUS="5 7" bash detection/ludongxiao/models/cmarkea-detr-layout-detection/run_validation.sh
```

[框评分](result/doclaynet_test_20261206T011813_724085470Z/standardized_detection/metrics.json) · [像素 F1](result/doclaynet_test_20261206T011813_724085470Z/semantic_metrics.json) · [逐页耗时](result/doclaynet_test_20261206T011813_724085470Z/forward_timings.csv)
