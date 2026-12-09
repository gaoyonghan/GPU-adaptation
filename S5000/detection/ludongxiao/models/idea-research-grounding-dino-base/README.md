# Grounding DINO Base 在 S5000 上的 COCO 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/idea-research-grounding-dino-base/weights/`。

```bash
bash detection/run-s5000.sh 'idea-research-grounding-dino-base' "$GPU" smoke
```

使用 `IDEA-Research/grounding-dino-base` 的 `model.safetensors`，仓库修订为 `12bdfa3120f3e7ec7b434d90674b3396eccf88eb`，权重 SHA-256 为 `5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21`。作者列出的 Base 权重训练数据包含 COCO。 [上游权重](https://huggingface.co/IDEA-Research/grounding-dino-base/tree/12bdfa3120f3e7ec7b434d90674b3396eccf88eb) · [作者的权重与训练数据说明](https://github.com/IDEA-Research/GroundingDINO#checkpoints)

评测使用 **Microsoft COCO 2017 目标检测验证集（`val2017`）**，覆盖完整 5,000 张原图、80 类、36,781 个原始标注框。共享目录为 `dataset/coco2017/`，评分直接读取 `annotations/instances_val2017.json`。已核对全部 JPEG 与原始标注的 SHA-256。 [COCO 官方数据](https://cocodataset.org/#download)

| 框 AP（IoU 0.50–0.95） | 框 AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 56.906661% | 74.246194% | 260.181819 ms/张 |

按类别 ID 升序将 80 个类名拼成一条英文提示词，使用点号分隔，分词后共 195 个 token。每个类的得分取其所属 token 的 sigmoid 概率平均值，按所有框与类别组合的得分取每图前 300 个结果。统一 `detection/evaluate.py` 提供 COCO bbox 评分，`maxDets=[1,10,100]`。 [原项目 COCO 评测入口](https://github.com/IDEA-Research/GroundingDINO/blob/856dde20aee659246248e20734ef9ba5214f5e44/demo/test_ap_on_coco.py)

图像使用权重附带的处理配置，短边 800、长边上限 1333，采用 ImageNet RGB 归一化。使用 MUSA FP32、batch=1，关闭 TF32，物理卡 4–7 各处理 1,250 张。每个分片预热 20 次。平均耗时取 5,000 次逐图同步模型前向的算术平均，包含图像与文本编码，排除读图、预处理、张量传输和后处理。

Transformers 4.51.3 的多尺度可变形注意力使用 PyTorch `grid_sample`。候选框中心的 0.01 与 0.99 严格边界先用整数比较。CPU 和 MUSA 抽查的 5 张图中，候选有效性和 Top-900 编码器候选集合一致。置信度至少 0.20 的 145 个输出框按类全部匹配，坐标分量最大绝对差为 0.071106 像素。全分数范围的匹配统计保存在交付核验中。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/idea-research-grounding-dino-base'
bash "$model/run_validation.sh"
```

脚本默认使用物理编号 4–7 的 S5000。可通过 `S5000_GPUS` 指定空闲卡的编号，多个编号用空格分隔。环境已登记为 `transformers-4.51.3-cpuvision`。

[结果摘要](result/coco2017_val_20261205T010404_493202531Z/summary.txt) · [评分 JSON](result/coco2017_val_20261205T010404_493202531Z/standardized_detection/metrics.json) · [交付核验](result/coco2017_val_20261205T010404_493202531Z/delivery_audit.json)
