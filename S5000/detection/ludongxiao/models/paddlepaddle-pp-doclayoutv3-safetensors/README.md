# PP-DocLayoutV3 在 S5000 上的 OmniDocBench 评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/paddlepaddle-pp-doclayoutv3-safetensors/weights/`。

```bash
bash detection/run-s5000.sh 'paddlepaddle-pp-doclayoutv3-safetensors' "$GPU" smoke
```

使用 `PaddlePaddle/PP-DocLayoutV3_safetensors` 发布的 `model.safetensors`。权重 SHA-256 为 `5ea422c6cc5fe759a47e1357c35639b58173508e025a3131cbe4b6ac59e2b85e`。 [原始权重](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors/tree/e4f489dc536556fc1be02b973ba06756e0d4a2ac)

数据集为 **OmniDocBench v1.6 完整评估集（evaluation，1,651 页）**，使用 `OmniDocBench.json` 和 `images/`。标注 SHA-256 为 `a45cd84b04ad8b793e775089640e6b681209abea33ead54c1828ddca35fae496`，与项目此前的评测快照一致。 [数据集快照](https://huggingface.co/datasets/opendatalab/OmniDocBench/tree/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec)

| 框 AP（IoU 0.50–0.95） | 框 AP50 | 平均前向推理耗时 |
|---:|---:|---:|
| 55.837029% | 69.556670% | 43.031558 ms/页 |

按项目此前的 7 类版面框口径评分，共 30,133 个标注框。类别为 `title`、`text`、`abandon`、`figure`、`table`、`isolate_formula`、`formula_caption`。使用 OmniDocBench 的 `poly2bbox` 坐标规则，预测类别按发布的 `inference.yml` 中的顺序映射。后处理使用原生框解码规则，每页取置信度最高的 300 个分类输出并应用 `0.001` 阈值。项目统一评测器使用 `pycocotools.COCOeval`，`maxDets=[1,10,100]`。 [OmniDocBench 版面评测代码](https://github.com/opendatalab/OmniDocBench/blob/85f760aa60e5f9f087e3f582109f55277937a565/dataset/detection_dataset.py)

使用 MUSA FP32、batch=1，关闭 TF32。原始图像处理器将输入缩放为 800×800。MUSA 直接生成 anchor 时有 97 个位置的有效性与 CPU 参考不同。部署代码调用上游 CPU 实现生成 anchor，并在预热前将结果缓存到每张 S5000。抽查第 1、789、1,651 页，框坐标、分数和类别均与原生后处理一致。每个分片先预热 20 次，逐页在前向前后同步 GPU。计时覆盖整个模型，包括框、掩码和阅读顺序分支。读图、预处理、传输和后处理在计时之外。

## 复跑

```bash
cd '/mnt/data/model inference for GPU adaptation'
model='detection/ludongxiao/models/paddlepaddle-pp-doclayoutv3-safetensors'
bash "$model/run_validation.sh"
```

脚本使用项目已有的 `transformers-5.9.0-cpuvision` 环境，默认分配物理编号 4、5、6、7。可通过 `S5000_GPUS` 指定空闲 GPU。运行目录内包含统一评测用的原始预测框、COCO 格式标注和逐页前向耗时。

[结果摘要](result/omnidocbench_v16_evaluation_20261205T013304_195566396Z/summary.txt) · [评分 JSON](result/omnidocbench_v16_evaluation_20261205T013304_195566396Z/standardized_detection/metrics.json) · [参考实现对照](result/omnidocbench_v16_evaluation_20261205T013304_195566396Z/reference_audit.json) · [交付核验](result/omnidocbench_v16_evaluation_20261205T013304_195566396Z/delivery_audit.json)
