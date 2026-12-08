# WildDet3D 昇腾 910B 适配

在原模型目录完成 `npu:0` 单卡 FP32 推理和固定十图冒烟。验证集为 `../../../../dataset/wilddet3d_val` 的 InTheWild v3 val，使用官方 text prompt 配置和单目 LingBot-Depth。检查点为 `weights/allenai/WildDet3D/wilddet3d_alldata_all_prompt_v1.0.pt`，严格加载通过 2011 个张量。当前阶段全量 2470 图待验证。

## 环境和运行方式

实测环境为 x86_64、Ascend 910B2C、CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu 和 torch-npu 2.7.1.post2。复用共享环境，在其上安装了 Vis4D 1.0.0、Lightning 2.6.5、SAM3 和 LingBot-Depth 的 Python 依赖及 Ninja。首次运行通过主机 C++ 编译器和 Ninja 构建 CPU 3D IoU，扩展缓存默认在环境的 `share/torch_extensions/`。版本关系已核对。[Ascend PyTorch 兼容表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

以下命令从模型目录执行。可通过 `ASCEND_HOME` 和 `MODEL_ENV_ROOT` 指定其他安装位置。默认数据集父目录从模型目录解析，可用 `MODEL_DATASET_ROOT` 指定。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_HOME:-/usr/local/Ascend/cann}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/allenai--WildDet3D/result/run_smoke
```

`inference.py` 要求每次推理使用新的结果目录。复跑时可将两条冒烟命令中的 `run_smoke` 同时改为 `run_smoke_002`。评测器的相对 `--run-dir` 路径从 `detection/` 解析。

后续全量验证使用以下独立目录，已检查命令展开。

```bash
python inference.py --phase full --output-root result/run_910b_001
python ../../../evaluate.py --run-dir gaoyonghan/models/allenai--WildDet3D/result/run_910b_001
```

运行目录分别保存预测、标注、协议、指标和状态。冒烟产物包括 `result/run_smoke/inference_output.json`、`evaluation_summary.json`、原生 `m027/smoke/status.json`、`timing.json` 和 `m027/smoke/native_predictions/detection_bbox/2D/score_coco/` 下的 `annotations.json`、`predictions.json`、`protocol.json` 与 `metrics.json`。

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-allenai-wilddet3d-py311}"
python3.11 -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
python3.11 -m pip --version
test ! -e "$MODEL_ENV_ROOT" || { echo "环境目录已存在，请设置新的 MODEL_ENV_ROOT" >&2; exit 1; }
python3.11 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-cann850-py311-torch271.txt"
python3.11 -m venv "$MODEL_ENV_ROOT"
source "$MODEL_ENV_ROOT/bin/activate"
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "../../environment/npu-detection-cann850-py311-torch271.txt"
python -m pip check
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "$MODEL_ENV_ROOT/bin/activate"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, "NPU available:", torch.npu.is_available())'
```

设备可用性取决于目标容器的设备映射与驱动配置。通过依赖和运行时检查后，在同一 Bash 会话中运行下方的模型推理与评测命令。
## 文件改动

| 文件 | 实际变更 |
| --- | --- |
| `inference.py`、`inference/entrypoint.json` | 保留项目推理和结果转换入口，固定 `npu:0`，校验阶段和样本上限，拒绝覆盖既有推理目录。 |
| `inference/native/run_m27_native.py`、`run_m27_native.sh`、`m27_native_config.py` | 从脚本位置解析源码、权重和数据路径，保留 CANN 的 Python 搜索路径，记录数据和检查点哈希。使用 `torch_npu` 支持的字符串路径进行 mmap 严格加载。 |
| `inference/native/m27_test_npu.py` | 使用 Lightning 单设备策略运行原 Vis4D 测试模块、数据模块和导出回调。仅加载所需 Vis4D 配置帮助函数，避开其他模型的编译扩展。同步 `npu:0` 后记录每次模型调用。 |
| `inference/native/m27_iou.py`、`m27_iou_registration.cpp`、上游 `wilddet3d/ops/{box3d,iou_box3d}.py` | 独立编译和调用原 Vis4D CPU 3D IoU 源文件，使用原算法并保留评测侧现有的数据检查。 |
| 上游 `wilddet3d/model.py`、`ops/profiler.py`、`ops/nystrom.py`、`depth/lingbot_backend.py`、`inference.py`、`optimize.py` | SAM3 与 LingBot-Depth 在当前 NPU 流顺序执行，设备与同步调用切换到 NPU。使用原 torchvision CPU NMS 并传回索引，保留类内抑制和原阈值。 |
| 上游 SAM3 `sam3/model_builder.py`、`sam3/model/{vitdet,decoder,position_encoding,model_misc,sam3_tracker_utils}.py` | 图片推理使用 PyTorch SDPA，严格加载后将视觉旋转编码拆为实数缓冲区，按输入设备维护位置和坐标缓存。延迟导入视频跟踪及交互使用的依赖。 |
| 上游 `configs/eval/in_the_wild/text.py` | 去掉测试阶段不会调用的训练损失导入。测试仍使用原图像变换、提示、类别映射和数据连接器。 |
| `inference/native/download_official_source.py`、`m27_source_hashes.json`、`inference/local_paths.json` | 校验原源码版本及适配文件的哈希，移除三份过期的 WildDet3D A100 启动模板和路径生成项。打包的上游训练、视频及 CUDA 源码快照仍用于溯源。 |
| `requirements.txt`、`inference/environment.json`、`../../environment/npu-detection-cann850-py311-torch271.txt`、`../../environment/model_environment.csv` | 更新实际依赖及共享环境映射。推理环境无需 NVIDIA wheel、Triton、xFormers 或 `vis4d_cuda_ops` 安装包。 |
| `README.md`、`delivery_status.json` | 指向 910B 启动说明并登记十图验证状态。 |

目录索引保持 `gaoyonghan/environment/` 与 `gaoyonghan/models/<model>/` 的结构。模型内部仍由 `inference.py`、`inference/`、`weights/`、`result/` 定位。[GitHub 参考目录](https://github.com/gaoyonghan/GPU-adaptation/tree/main/a100/classification/gaoyonghan)

## 验证结果

- 固定种子 27 的 FP32 小张量测试中，SDPA 相对 PyTorch CPU 的最大绝对误差为 `4.77e-7`，SAM3 实数 RoPE 相对原复数实现的最大绝对误差为 `0`。原 CPU 3D IoU 对相同、半重叠和分离立方体得到 `1.0`、`0.33333337`、`0.0`。类内 NMS 保留预期索引 `[0, 2, 3]`。
- 实测运行时将 `torchvision::roi_align`、`aten::_addmm_activation.out` 和 `aten::_assert_async` 回落到 CPU。前两项固定输入与直接 CPU 计算的最大绝对误差为 `0`。模型实例和输入走 `npu:0`，统一 COCO bbox 评测在 CPU 执行。
- 冒烟覆盖图像 ID 0 至 9，包含 2 张无预测样本。原生 2D 和 3D 预测可用，统一评测生成 1,892 条标准化 2D bbox 预测的指标。当前阶段的任务指标为项目口径 COCO bbox AP/AR。
- A100 对照使用历史全量运行 `result/full_20261121_092030_2cb937` 的相同十图，校验标注和检查点 SHA-256 后，用同一个 `evaluate.py` 复算。另一个历史冒烟 `result/a100_four_smoke_v4_20261117` 同图有 2,791 条预测，复算 AP 为 8.95%，与历史全量同图结果相差较大。差异来源尚未确认。

| 十图指标 | A100 历史全量同图 | 910B 冒烟 | 变化 |
| --- | ---: | ---: | ---: |
| COCO bbox AP | 67.50% | 68.20% | +0.70 个百分点 |
| AP50 | 86.15% | 87.02% | +0.87 个百分点 |
| AP75 | 79.83% | 80.70% | +0.87 个百分点 |
| AR100 | 75.00% | 75.00% | 0.00 个百分点 |
| 预测框数 | 1,883 | 1,892 | +9 |
| 同步模型耗时，十次总计 | 6.38 s | 22.33 s | 3.50 倍 |

两端计时均包含模型后处理及首图开销。排除首图与两张无预测图后，剩余七次前向平均约为 A100 0.70 s 和 910B 1.87 s。A100 历史环境使用 PyTorch 2.8.0 的 NVIDIA 预览构建，910B 使用 PyTorch 2.7.1 和 torch-npu。

按同图同类、最大总 2D IoU 一对一配对后，1,543 对预测达到 IoU ≥ 0.90。下表对每对预测取各分量最大绝对差。

| 数值 | 中位数 | P95 | 最大值 |
| --- | ---: | ---: | ---: |
| 2D 框坐标，像素 | 0.336 | 1.738 | 9.090 |
| 置信得分 | 0.0000840 | 0.00123 | 0.0383 |
| 3D 中心，米 | 0.0108 | 0.229 | 1.037 |
| 3D 尺寸，米 | 0.00176 | 0.0191 | 0.124 |
| 旋转矩阵分量 | 0.000773 | 0.0152 | 0.399 |

使用最终入口在独立临时目录复跑了十图和统一评测。原生 2D/3D 预测和标准化预测逐字节一致，指标一致。复跑临时目录、失败重试目录及冒烟生成的 Matplotlib 缓存和空输出目录已清理。

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 2470 张图像。AP 64.3280%、AP50 83.3690%、AP75 70.8118%、AR100 76.0245%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

与历史 A100 全量标注和 COCO bbox 口径一致，AP 从 64.2833% 变为 64.3280%，差异 +0.0447 个百分点。2,470 次同步模型调用合计 4,484.477 秒。统一 bbox 评分包含 274 张无预测图像。
