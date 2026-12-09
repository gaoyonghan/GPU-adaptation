# allenai/WildDet3D 在 S5000 上的评测

## S5000 启动

从 Git 仓库的 `S5000/` 目录按[目标检测说明](../../../README.md)配置镜像和 `S5000_ASSET_ROOT`。模型权重读取原部署的 `detection/ldx/models/allenai-wilddet3d/weights/`。

```bash
bash detection/run-s5000.sh 'allenai-wilddet3d' "$GPU" smoke
```

使用 `wilddet3d_alldata_all_prompt_v1.0.pt`，严格加载模型的 SAM3、LingBot-Depth 和 3D 预测头。评测数据为 **WildDet3D-Bench 官方 InTheWild v3 validation（2,470 张图，785 类）**，使用 text prompt 和官方单目深度配置。 [检查点](https://huggingface.co/allenai/WildDet3D/blob/161edb26239f58d8973045517d9c8b179c515f73/wilddet3d_alldata_all_prompt_v1.0.pt) · [官方代码与评测](https://github.com/allenai/WildDet3D) · [论文](https://arxiv.org/abs/2604.08626)

保留官方数据处理、提示和评分器。SAM3 几何分支的 ROIAlign 与类内 NMS 使用 torchvision CPU 算子，随后将结果返回 MUSA。3D IoU 按原算法在 CPU 上计算。AP₃D 在 0.05 至 0.50 的 3D IoU 阈值上平均，步长 0.05。AP50₃D 使用 0.50 的 3D IoU 阈值。

| AP₃D（IoU 0.05–0.50） | AP50₃D | 平均前向推理耗时 |
|---:|---:|---:|
| 10.397182% | 2.450685% | 860.314544 ms/张 |

FP32、batch=1。同步计时覆盖完整原生模型调用及模型内置后处理，包含每个分片的首张图。全量以互斥图像 ID 分成 12 片，合并原生预测后统一评分。权重文件和完整验证集标注均通过 SHA-256 核对。

```bash
cd '/mnt/data/model inference for GPU adaptation'
S5000_GPUS="4 5 6 7" bash detection/ludongxiao/models/allenai-wilddet3d/run_validation.sh
```

[评分明细](result/inthe_wild_v3_val_20261206T012648_362445332Z/metrics.json) · [逐图计时](result/inthe_wild_v3_val_20261206T012648_362445332Z/forward_timings.json) · [原生评分输出](result/inthe_wild_v3_val_20261206T012648_362445332Z/native_metrics.log)
