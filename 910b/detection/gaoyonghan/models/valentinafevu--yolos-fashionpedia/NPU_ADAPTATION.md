# 昇腾 910B 适配

已在 Ascend 910B2C 的 `npu:0` 使用 FP32 和 batch 1 完成 Fashionpedia 原验证集前 10 图推理与统一 CPU COCO bbox AP/AR 评测。Parquet 预检得到 1,158 图、8,781 个标注框和 46 类。样本 ID、输入图像 SHA256 及数据集 SHA256 见 [固定样本对照](result/run_smoke/fixed_input_comparison.json)。全量验证待执行。

## 文件修改

- 此前已修改的 `inference.py`、`inference/entrypoint.json`、`inference/native/npu_runtime.py` 和 `resources/runtime/project/timing_runtime/sitecustomize.py` 在本轮通过数据集验证。模型前向固定 `npu:0`，禁用卷积和矩阵乘的 HF32，计时在前向调用两侧同步 NPU。入口的默认冒烟目录为 `run_smoke`，默认全量目录为 `run_910b_001`。
- `inference/native/run_model.py` 和 `inference/native/models.json` 及对应路径模板使用模型相对路径加载类别配置。原配置指向 A100 主机路径，补齐 Parquet 后仍无法由该路径读取类别。
- `run_model.py` 以原始行序选取样本，保存原生标注的对应范围和实际完成的图像 ID，供统一评测验证预测覆盖。运行指纹包含样本上限，原生入口也按样本范围默认选取独立目录。预检验证包、设备及数据集规模。
- `inference/native/setup_env.sh`、对应路径模板和 `inference/native/check_environment.py` 使用共享 Ascend 环境和真实 NPU 算子检查。`requirements.txt` 与 `inference/environment.json` 增补 Hugging Face Hub、Safetensors 的实际版本。模型运行清单与环境脚本均已清除 CUDA 专用包。
- `README.md` 指向当前记录，原数据缺失记录归档到 [provenance](provenance/npu_dataset_blocker.md)。共享环境登记更新了本模型的验证状态。

沿用原 `pytorch_model.bin`、Transformers 4.50.0 的本地 processor、46 类映射、阈值 0.0 和原 COCO xywh 转换。实际输出每图 100 条检测，未调用自定义编译扩展。Transformers 提示旧 `max_size` 字段已弃用，本次保留权重自带的 processor 配置。

## 环境与命令

复用 `npu-detection-cann850-py311-torch271`。CANN 8.5.0、Python 3.11.17、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、torch-npu 2.7.1.post2。以 [requirements.txt](requirements.txt) 离线核对，依赖全部已安装。测试使用 PyArrow 19.0.1 和 pycocotools 2.0.8。

从 `detection/gaoyonghan/` 执行。为保留已有结果，复跑请给推理与评测指定同一个新的、未占用的结果目录。

复制或移动环境后，先按[环境迁移说明](../../environment/README.md#迁移环境)在当前终端设置两个目录并执行一次路径初始化，再运行下列命令。

```bash
source "${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"
source "${MODEL_ENV_ROOT:-../../env/gaoyonghan/detection/npu-detection-cann850-py311-torch271}/bin/activate"
python models/valentinafevu--yolos-fashionpedia/inference.py --phase smoke --max-images 10 --output-root result/run_smoke
python ../evaluate.py --run-dir gaoyonghan/models/valentinafevu--yolos-fashionpedia/result/run_smoke

python models/valentinafevu--yolos-fashionpedia/inference.py --phase full --output-root result/run_910b_001
python ../evaluate.py --run-dir gaoyonghan/models/valentinafevu--yolos-fashionpedia/result/run_910b_001
```

## 在新容器创建独立环境

按本模型在 `model_environment.csv` 中映射的依赖清单 `npu-detection-cann850-py311-torch271.txt` 创建独立环境。映射指定 Python 3.11.17 和 Ascend 910B2C。目标容器需安装匹配的 Ascend 驱动及 CANN 8.5.0。
准备 `WHEELHOUSE`，包含该清单及其递归引用的 requirements 文件所需的全部 wheel，并与目标 CPU 架构和 Python 3.11 兼容。清单中的 PyTorch、torchvision、torch-npu wheel 须使用与 CANN 8.5.0 匹配的构建。先执行离线 dry-run，wheel 缺失时不会创建虚拟环境。

以下命令从本模型目录执行。

```bash
: "${WHEELHOUSE:?请设置包含该模型完整 Python wheel 的绝对路径}"
MODEL_ENV_ROOT="${MODEL_ENV_ROOT:-$HOME/.venvs/detection-valentinafevu-yolos-fashionpedia-py311}"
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
## 实测结果

- 统一 bbox AP 为 **26.1014%**，AP50 为 **51.5484%**。历史 A100 预测在相同 10 张图、相同标注和同一评测器上复算得到 AP 26.3367%，AP50 51.5484%。AP 差值为 -0.2354 个百分点。[指标](result/run_smoke/m010/m10-yolos-fashionpedia/score_coco/metrics.json)
- 两侧均为 1,000 条预测，按同图、同类、最大总 IoU 进行一对一匹配，IoU ≥ 0.5 的匹配框有 998 个。框 xywh 的每框最大绝对误差 P95 为 0.6918 像素，最大值为 8.2675 像素。置信度平均绝对误差为 0.000434。[数值对照](result/run_smoke/fixed_input_comparison.json)
- 同序 batch 1 同步前向 10 次，910B 合计 0.878 秒，历史 A100 为 0.926 秒。首图分别为 763.6 ms 和 265.4 ms，其余 9 图平均分别为 12.7 ms/图和 73.5 ms/图。仅统计模型前向，包含各自历史运行中的软件与首次调用差异。
- 已核对标准化标注与预测 SHA256、10 图覆盖及评测完成状态。尝试让全量入口使用已有冒烟目录时，入口拒绝覆盖。[冒烟状态](result/run_smoke/inference_output.json)

## 迁移后的全量评测验证

2026-12-05 从记录的工作目录执行环境激活、全量推理和迁移后的统一评测。运行目录为 `result/run_910b_001`。

覆盖 1158 张图像。AP 11.2433%、AP50 21.1992%、AP75 10.7085%、AR100 22.9468%。

[统一评测汇总](result/run_910b_001/evaluation_summary.json)

相同标注和指标口径下，COCO AP 相对历史 A100 变化为 1号评分包 +0.0176 个百分点。
