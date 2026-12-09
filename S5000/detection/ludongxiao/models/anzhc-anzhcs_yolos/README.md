# Anzhc Face v4 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/anzhc-anzhcs_yolos/weights/`。

```bash
bash detection/run-s5000.sh 'anzhc-anzhcs_yolos' "$GPU" smoke
```

使用 `Anzhc/Anzhcs_YOLOs` 的通用人脸分割权重 `Anzhc Face seg 640 v4 y11n.pt`。仓库修订为 `f5a2306d7fed4f3cfc26c25ff1ab2e3f3cfce855`，权重 SHA-256 为 `1e77ad7bd349babd8a4a90478bfc965348642b63a8d95d3b43ee13db42fd0a64`。推理使用权重记录的 Ultralytics 8.4.2。 [上游模型](https://huggingface.co/Anzhc/Anzhcs_YOLOs)

评测数据集为 **Landmark-guided face Parsing（LaPa）官方 test 划分**，覆盖完整 2,000 张图，每张有一个目标人脸框。标注框取脸部解析标签 1–9 合并区域的最小外接矩形，面积沿用合并像素数。LaPa 是本次使用的公开替代评测集。模型作者的训练和验证集为自标私有数据。 [LaPa 官方数据集](https://github.com/jd-opensource/lapa-dataset) · [标签定义](https://raw.githubusercontent.com/jd-opensource/lapa-dataset/master/labelmap.txt)

| 框 AP（IoU 0.50–0.95） | 框 AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 19.169818% | 37.787885% | 7.927807 ms/张 |

数据来自 `kiyoonkim/LaPa` 镜像修订 `d6c55deab9b020c8970597c70ba9b147edf1cdd6`。从 TAR.GZ 的前 320 MiB 分段读取完整 `LaPa/test` 后，读到了下一划分 `LaPa/val` 的目录项。已逐一复核 2,000 组原图和像素标注的 SHA-256。共享数据目录为 `dataset/lapa/test/`，其中的 `provenance.json` 记录来源与标注校验值。 [数据镜像](https://huggingface.co/datasets/kiyoonkim/LaPa/tree/d6c55deab9b020c8970597c70ba9b147edf1cdd6)

MUSA FP32、batch=1、关闭 TF32，按 640 像素最长边做矩形 LetterBox，首图预热 20 次。计时包含同步模型前向、框解码和分割原型生成，排除读图、预处理、传输、CPU NMS 和掩码后处理。保留原生分割后处理的非空掩码筛选，置信度下限 0.001、NMS IoU 0.7、每图最多保留 300 框。评分使用项目统一 COCO bbox 协议，`maxDets=[1,10,100]`。

前 5 张图的 CPU 和 MUSA 输出匹配了全部 56 个预测框，坐标分量最大绝对差为 0.000683 像素。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/anzhc-anzhcs_yolos'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 6 的 S5000 和已登记的 `ultralytics-8.4.2-cpuvision` 环境。将新运行目录作为首个参数后，可加 `--limit 5` 或 `--device cpu`。LaPa 数据准备入口为 `dataset/lapa/prepare_lapa.py`，依次传入 `dataset/lapa/archives/LaPa.test-prefix.tar.gz` 和 `dataset/lapa/test`。

[结果摘要](result/lapa_test_20261204T133209_997353003Z/summary.txt) · [评分 JSON](result/lapa_test_20261204T133209_997353003Z/standardized_detection/metrics.json) · [交付核验](result/lapa_test_20261204T133209_997353003Z/delivery_audit.json)
