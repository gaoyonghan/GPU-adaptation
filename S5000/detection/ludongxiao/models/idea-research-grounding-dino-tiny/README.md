# Grounding DINO Tiny 在 S5000 上的 COCO 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/idea-research-grounding-dino-tiny/weights/`。

```bash
bash detection/run-s5000.sh 'idea-research-grounding-dino-tiny' "$GPU" smoke
```

使用 `IDEA-Research/grounding-dino-tiny` 发布的 Swin-T 模型 `model.safetensors`，仓库修订为 `a2bb814dd30d776dcf7e30523b00659f4f141c71`，权重 SHA-256 为 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`。 [上游权重](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)

评测使用 **Microsoft COCO 2017 目标检测验证集（`val2017`）**，覆盖全部 5,000 张原图、80 类、36,781 个原始标注框。共享数据位于 `dataset/coco2017/`，评分直接读取官方 `annotations/instances_val2017.json`。已核对全部 JPEG 与原始标注的 SHA-256。 [COCO 官方数据](https://cocodataset.org/#download)

| 框 AP（IoU 0.50–0.95） | 框 AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 48.499614% | 64.421323% | 217.668703 ms/张 |

按类别 ID 升序将 80 个 COCO 类名用点号拼接成 195 个 token 的提示词。每个类的得分取所属 token 的 sigmoid 概率平均值，每图保留分数最高的 300 个框与类别组合。使用项目的 `detection/evaluate.py` 按统一 COCO bbox 评分，`maxDets=[1,10,100]`。 [原项目 COCO 评测入口](https://github.com/IDEA-Research/GroundingDINO/blob/856dde20aee659246248e20734ef9ba5214f5e44/demo/test_ap_on_coco.py)

原始图像处理器以短边 800、长边上限 1333 缩放，并执行 ImageNet RGB 归一化。MUSA FP32、batch=1、关闭 TF32。物理卡 4–7 各处理 1,250 张，每个分片预热 20 次。平均耗时取 5,000 次逐图同步模型前向的算术平均，包含图像与文本编码，排除读图、预处理、张量传输及后处理。

复用 Transformers 4.51.3 的 PyTorch `grid_sample` 实现多尺度可变形注意力。在 MUSA 上对两阶段候选框中心的 0.01 和 0.99 严格边界使用等价整数比较。前 5 张图的 CPU 和 MUSA 对照中，置信度至少为 0.20 的 90 个框均按类别在 0.1 像素内匹配。全分数范围的匹配统计、原图校验和逐图计时覆盖情况均记入交付核验。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/idea-research-grounding-dino-tiny'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 4–7 的 S5000。可通过 `S5000_GPUS` 指定空闲卡，多个编号以空格分隔。环境已登记为 `transformers-4.51.3-cpuvision`。

[结果摘要](result/coco2017_val_20261205T011542_935034821Z/summary.txt) · [评分 JSON](result/coco2017_val_20261205T011542_935034821Z/standardized_detection/metrics.json) · [交付核验](result/coco2017_val_20261205T011542_935034821Z/delivery_audit.json)
