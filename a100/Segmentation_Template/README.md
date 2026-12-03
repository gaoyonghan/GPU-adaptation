# Segmentation 推理模板

模型共用一套样本读取、推理、预测缓存、评测数据集导出（coco格式）和评测流程。
相同子任务的模型使用同一个适配器，如SegFormer B0 与 B1 ，不同的子模型通过另一个适配器接入，如MODNet 。数据集读取和模型适配分别维护在 `components/datasets/` 和 `components/sub_task/`。
模板从完整项目中选取了三个模型。

| 模型 | 子任务 | 数据集格式 | 推理后端 |
| --- | --- | --- | --- |
| SegFormer B0 | `semantic` 语义分割 | ADE20K | PyTorch |
| SegFormer B1 | `semantic` 语义分割 | ADE20K | PyTorch |
| MODNet | `matting` 人像抠图 | PPM-100 | ONNX Runtime |

## 目录

```text
segmentation/
├── config.yaml                    # 模型、数据路径、设备和精度
├── inference.py                   # 公共推理入口
├── evaluate.py                    # 对 COCO 评测包评分
├── inference/
│   ├── config.py                  # 解析配置，定位模型和输出
│   ├── dataset.py                 # 读取样本、写入预测缓存
│   ├── prediction.py              # 公共预测结构
│   ├── runner.py                  # 加载模型、预热、前向和记录计时
│   ├── forward_timing.py          # 前向计时
│   ├── bundle.py                  # 将预测缓存导出为 COCO 评测包
│   ├── coco_masks.py              # COCO 掩码编码、解码和校验
│   └── components/
│       ├── registry.py            # 依据 adapter 字段加载模型适配器
│       ├── datasets/
│       │   └── sources.py         # 定位数据集及其样本清单
│       └── sub_task/
│           ├── semantic/
│           │   └── segformer/
│           │       ├── adapter.py
│           │       └── model.py
│           └── matting/
│               └── modnet/
│                   └── adapter.py
└── qiuchuangxin/
    ├── environment/
    │   ├── README.md              # 环境安装说明
    │   ├── requirements-main.txt  # 主环境依赖
    │   └── model_environment.csv  # 模型与环境映射
    └── models/
        └── <model_name>/
            ├── README.md
            ├── weights/
            │   ├── model.json     # 子任务、适配器、权重和数据集配置
            │   └── checkpoint/    # 放置本地权重
            └── result/            # 运行后生成
```

## 在 CPU 上运行

在项目根目录按环境说明建立并激活 Python 3.10 环境。 [环境安装说明](segmentation/qiuchuangxin/environment/README.md)

按所选模型的 `weights/model.json` 中的 `weight_path` 放置本地权重。参见各模型的权重路径和文件说明。 [SegFormer B0](segmentation/qiuchuangxin/models/nvidia__segformer-b0-finetuned-ade-512-512/README.md) · [SegFormer B1](segmentation/qiuchuangxin/models/nvidia__segformer-b1-finetuned-ade-512-512/README.md) · [MODNet](segmentation/qiuchuangxin/models/Xenova__modnet/README.md)

将命令中的 `/path/to/prepared-datasets` 替换为包含样本清单的本地数据集路径。

```bash
cd segmentation
python inference.py --list-models

model=nvidia__segformer-b0-finetuned-ade-512-512
output="qiuchuangxin/models/$model/result/run"

python inference.py --model "$model" --dataset-root /path/to/prepared-datasets --result-dir "$output"
python -m inference.bundle --model "$model" --result-dir "$output"
python evaluate.py --model "$model" --result-dir "$output"
```

将 `model` 改为 `nvidia__segformer-b1-finetuned-ade-512-512` 或 `Xenova__modnet` 即可换模型。推理参数可写入 `config.yaml`，命令行参数可覆盖对应配置。重复推理时请为 `output` 选择新的运行子目录。

导出阶段完成 COCO 评测包的完整性校验。评测阶段直接读取导出后的真值和预测，计算指标并写入 `results.json`。

### 运行输出

- `prediction_cache/` 保存推理预测，供导出阶段读取。
- `environment.json` 和 `timing.json` 保存运行环境和计时。
- `coco_bundle/` 保存导出的评测包。需要同时导出预测图像时，可在导出命令中加 `--export-mode full`。
- `results.json` 保存评分。

## 接入自己的数据和模型

通过 `--dataset-root` 或 `config.yaml` 的 `data.root` 指定已整理的数据目录。目录可直接包含 `evaluation_samples.jsonl`，也可先按数据集名称建立子目录。样本清单每行包含 `sample_id`、`split` 和 `assets`。在 `assets` 中使用 `role` 和 `path` 记录图像（`image`）与标注（`ground_truth`），路径相对于对应数据目录。ADE20K 标注使用单通道 PNG 类别 ID，取值 1–150，0 和 255 忽略。PPM-100 标注使用灰度 Alpha 图，取值 0–255。

1. 为同系列模型添加 `qiuchuangxin/models/<model_name>/weights/model.json`，沿用已有的 `adapter`，并填写新权重和数据集配置。
2. 接入新模型系列时，在 `inference/components/sub_task/<sub_task>/<model_family>/` 实现适配器，并在 `registry.py` 注册。适配器提供 `create_adapter(config, weights, device, precision)` 和实例的 `predict(sample)`。可参照已有适配器返回 `Prediction`。
3. 使用 `inference.py --list-models` 检查模型是否能被发现，再以 `--limit 1` 验证样本、预测和评测输出。

项目的 Git 忽略规则排除权重、运行结果和本地环境，模型配置随源码提交。
