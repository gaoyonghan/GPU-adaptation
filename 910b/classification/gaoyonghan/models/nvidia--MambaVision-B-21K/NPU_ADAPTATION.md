# nvidia--MambaVision-B-21K NPU 适配记录

## 适配结论与运行环境

昇腾 910B 冒烟和全量推理均已完成，两个阶段均通过统一评测。全量包含 1 个评分分支。

环境为 `npu-e07`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。使用昇腾 910B 单卡。全量记录中的逻辑设备为 `npu:0`。

## 实际修改的文件

| 文件 | 修改内容 |
| --- | --- |
| `weights/nvidia/MambaVision-B-21K/modeling_mambavision.py` | 将 `mamba_ssm` 的 CUDA selective scan 换成 FP32 PyTorch 张量运算。对可变 B、C 的递推做并行前缀计算，保持 delta bias、softplus、D 跳连、输出 dtype 和原 mixer 的拼接顺序。原 einops 维度变换改为等价的 transpose、reshape、expand。 |
| `inference/native/run_model.py`、`inference/native/timing.py` | 直接导入已核对的本地发布者模块并严格检查权重加载。仅接受单设备 `npu:x`，关闭 NPU HF32，用同步后的 NPU Event 统计纯前向并记录峰值设备内存。保留发布者预处理、分类输出以及原 CPU 指标逻辑。 |
| `inference.py`、`inference/entrypoint.json` | 默认用 `npu:0` 启动。冒烟和全量分别运行，入口会检查输出根目录的阶段，并把运行时缓存和日志落在对应结果目录。入口直接使用已经定位的 910B 路径。 |
| `inference/native/models.json` | 记录原发布者源码和 NPU 源码的独立 SHA‑256。继续校验原 checkpoint、配置、标签、数据索引和图片 CRC32。 |
| `inference/output_format/classification_inventory.json` | 统一评测导出原指向 A100 的 `/mnt/aoss` 工作区。类别、GT 和数据来源改读此模型在 910B 的本地清单与冻结索引。 |
| `requirements.txt`、`inference/environment.json`、`inference/native/setup_env.sh` | 将运行依赖对齐已验证的 `npu-e07`，移除 `mamba-ssm`、Triton、NVIDIA CUDA wheel 和已由原生 PyTorch 维度操作替代的 einops。环境脚本核验现有 venv。 |

环境为 `SenseTime_910Bx4_hld` 的单卡 `npu:0`，CANN 8.5.0、Python 3.11.16、torch 2.7.1+cpu、torch-npu 2.7.1.post2、torchvision 0.22.1+cpu。推理使用 FP32、batch size 1、预热 10 次。数据使用 `/data/lijianxu/dataset/prepared/imagenet1k_val/val`，按模型冻结索引 `inference/native/indices/179.jsonl` 逐张核对 CRC32。

- `requirements.txt` 和 `inference/environment.json` 记录当前模型实际使用的 910B 依赖。
- `README.md`、`paths.json`、`delivery_status.json`、`inference/entrypoint.json` 已对齐 910B 交付信息。

## 数据、权重与评测口径

- 模型权重根目录 `weights`。
- 统一评测入口 `/data/lijianxu/classification/evaluate.py`。
- 数据与索引
  - `/data/lijianxu/dataset/prepared/imagenet1k_val/val`
  - `/data/lijianxu/classification/gaoyonghan/models/nvidia--MambaVision-B-21K/inference/native/indices/179.jsonl`

- 评测资格 `original_exact`，ImageNet-1K validation。

- A100 历史基线目录名 `full_20261121_092030_2cb937`。

在模型目录使用以下入口运行。每次冒烟和全量分别指定各自的输出目录。

```bash
source /usr/local/Ascend/cann/set_env.sh
source /data/lijianxu/env/gaoyonghan/classification/npu-e07/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python /data/lijianxu/classification/evaluate.py --run-dir "$PWD/result/run_910b_002"
```

## 验证结果

**冒烟** [run_smoke](result/run_smoke) · [inference_output.json](result/run_smoke/inference_output.json) · [evaluation_summary.json](result/run_smoke/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m179](result/run_smoke/m179/smoke/m179/standardized_classification) | 10 | 10 | 90.0000% | 100.0000% | 90.0000% |

**全量** [run_910b_001](result/run_910b_001) · [inference_output.json](result/run_910b_001/inference_output.json) · [evaluation_summary.json](result/run_910b_001/evaluation_summary.json)

| 结果分支 | 评测包样本 | 计分样本 | Top-1 | Top-5 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [m179](result/run_910b_001/m179/full/m179/standardized_classification) | 50,000 | 50,000 | 84.8700% | 97.4820% | 84.6896% |

### 已记录的固定输入、指标和性能对比

- **算子**。按本模型实际的 196 和 49 序列长度测试，状态维为 8。910B 实现相对 CPU 逐步递推的最大绝对误差分别为 `4.7684e-5` 和 `1.9073e-5`，A100 CUDA 扩展在同一参考下分别为 `9.1553e-5` 和 `2.6703e-5`。两端均通过 `rtol=1e-4, atol=1e-4`。
- **固定输入**。ImageNet 验证图 1、180、50000 经两端预处理后张量 SHA‑256 一致。三张图的 Top‑5 排序全部一致。Logits 最大绝对误差分别为 0.01337、0.01561、0.01070，余弦相似度均大于 0.999993。三张图的 `rtol=1e-3, atol=1e-3` 逐元素检查均未通过。A100 固定输入验证使用同一模型权重、原 CUDA 扩展和 cuDNN TF32。
- **冒烟**。10 张图全部完成，`evaluate.py` 计算 Top‑1 90.0%、Top‑5 100.0%。首轮原生预测已成功，随后导出因旧 A100 路径失败。修正索引和类别来源路径、使用绝对路径调用评测器后，原冒烟产物完成独立评测。
- **全量**。50,000 张均完成 `evaluate.py` 评测。A100、910B 的预测逐条对齐冻结索引中的样本 ID 与标签，两端冻结清单的 ID、标签和 CRC32 记录一致。未发现数据缺失。全量推理保存 50,000 张预测后，原 CPU 交叉熵计算因遗漏 `math` 导入中断。补回导入，核对全量预测与逐批记录后继续评分，并保留原前向及端到端计时。

| 指标 | A100 历史全量 | 910B 全量 | 差异 |
| --- | ---: | ---: | ---: |
| Top‑1 | 84.868% | 84.870% | +0.002 个百分点 |
| Top‑5 | 97.488% | 97.482% | -0.006 个百分点 |
| 前向平均耗时 | 12.489 ms/图 | 10.226 ms/图 | -2.263 ms/图 |
| 前向吞吐 | 80.07 图/秒 | 97.79 图/秒 | |
| 端到端吞吐 | 19.52 图/秒 | 56.49 图/秒 | |

A100 历史计时的设备日志显示同机有 GPU 负载。表中耗时和吞吐是两次实际运行的观测值。纯前向口径均使用设备事件，端到端含读图、预处理、传输、推理和后处理。

## 限制与待办

本次冒烟和全量流程均完成。适用的数据范围与资格见上文。
