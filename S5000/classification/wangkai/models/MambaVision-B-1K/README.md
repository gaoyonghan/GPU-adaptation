# MambaVision-B-1K：S5000 单卡 ImageNet 分类

统一入口 `inference.py` 负责权重校验、预处理、原始模型加载、单卡前向、Top-5 输出、格式转换及调用公共 `classification/evaluate.py`。代码路径按脚本位置推导；共享数据不复制，运行时不依赖其他模型目录。

## 权重与原生代码

- 来源 https://huggingface.co/nvidia/MambaVision-B-1K ，固定 revision `0245cefe77658b997f2061d7f7bed0895fb22101`。
- `weights/model.safetensors`：390,807,536 bytes，SHA256 `ccb5ad877adfa27edfd3bc4d5d8f0b3fd9fdd9be1ec88fa25c1577471ce8201f`。
- `weights/config.json`：SHA256 `0dc137095e68aeb139901adafaf1b5629cb3f7cfab0c9067cdfdd1e07aab82e7`。
- 同一 revision 的 modeling_mambavision.py、configuration_mambavision.py、原始 README 和 LICENSE 保留在 inference/upstream/；运行时核验原始代码哈希。
- 严格加载原始 1000 类分类头和所有参数，B 型配置为 dim=128、depths=[3,3,10,5]，未使用 L2 型权重。

## MUSA 适配与核验边界

原生模型依赖 mamba_ssm CUDA selective_scan_fn。仅在内存加载原始代码时将该 import 定向到本模型的 selective_scan_musa.py，其他原始计算流程和模型参数保持原样。该实现以 FP32 PyTorch 张量运算组合仿射递推前缀，覆盖完整序列，没有状态截断；加法重排会产生小量浮点误差。只支持本模型实际使用的 real、variable-B/C 形式，不支持的模式显式报错。

这套实现可经 torch_musa 在 S5000 上执行，不安装 CUDA mamba-ssm 扩展，也不将模型前向退回 CPU。TF32 矩阵乘法及卷积显式关闭；当前仅开放 FP32。性能属于 PyTorch MUSA 适配实现，不能标成原生 CUDA 融合算子性能。

CPU 准备核验：16 组 scan（长度1/7/49/196、softplus 开关、gate 开关，含最后状态）对比官方 mamba v2.2.4 selective_scan_ref；完整 B 模型在 2 张 ImageNet 图片上比较前缀 scan 与官方逐步递推的 logits 和 Top-5；同时检查严格权重加载、1000 类类别顺序、双进程图片加载和公共评分计数。官方参考文件 SHA256 为 `c79f4432536402fe4d6c1026ccf8d5fc0aaa62b790e9a622295aee14ac45dbcc`。CPU 记录位于 result/preparation_cpu_*/check_report.json，不属于 S5000 实验精度或性能结果。

准备阶段没有执行 GPU 实验。实际 MUSA 算子兼容性、精度及性能由下面用户启动的单卡冒烟和全量实验验证。

## 数据与预处理

共享数据为项目 dataset/imagenet-1k/val，hf_labels.csv 提供50,000张验证图像的真实标注，imagenet1k_synsets.txt 提供1000类标准顺序。每类50张，准备时检查无缺失图片。脚本保存标注和类表 SHA256，结束时重新核验不变，并检查类顺序与 timm ImageNetInfo 相同。

使用原始配置：RGB、bicubic resize 与中心裁剪至224×224，crop_pct=1.0、crop_mode=center，ImageNet mean=[0.485,0.456,0.406]、std=[0.229,0.224,0.225]。指标为原始分类头的 Top-1、Top-5；无需文本编码器或重新训练。

## 环境与执行

使用既有 `/home/ecs-user/.venvs/wk-musa-s5000`：torch/torch-musa 2.11.0.post2+musa5.2.0、torchvision 0.26.0.post2+musa5.2.0、transformers4.51.3、timm1.0.24、einops0.8.1、safetensors0.8.0。共享清单位于 wk/environment/wk-musa-s5000.txt，模型映射位于 model_environment.csv。

GPU5 是准备时观察到的空闲物理卡，执行前按实际占用调整 MUSA_VISIBLE_DEVICES；逻辑设备固定 musa:0。仅允许恰好一张可见 GPU。以下整段先跑32张，再跑50,000张；冒烟失败即停止。

```bash
(
set -e
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/MambaVision-B-1K"
python inference.py --device musa:0 --precision float32 --batch-size 8 --num-workers 4 --limit 32
python inference.py --device musa:0 --precision float32 --batch-size 8 --num-workers 4
)
```

## 统一输出与复现

每次生成独立 result/smoke_* 或 result/imagenet_val_*，包括 predictions.jsonl、summary.json、run.log、status.json、run_record.json、dataset_manifest.json、evaluation_summary.json 及 standardized_classification/ 下的 annotations.json、predictions.json、protocol.json、metrics.json。公共评分器不做模型前向，原生计数与公共 Top-1/Top-5 必须一致。

mean_forward_ms_per_image 为 MUSA 同步后的纯前向总时长/图像数，不含warmup、预处理、数据传输和输出；images_per_second 包含 warmup、加载及写入。请分别填写对应统计列。

inference.py 自动执行下载校验辅助脚本，已下载文件验证通过时不访问网络。重下载可用 `python inference/download_weights.py --endpoint https://huggingface.co`，按固定 revision 和 SHA256 校验，不会覆盖校验失败的已有文件。只检查可用 `python inference/download_weights.py --verify-only`。重新做 CPU 准备核验可用 `MUSA_VISIBLE_DEVICES= python inference/check_cpu.py`（需先按上方导出动态库路径）。
