# 王旭的分类模型运行环境

S5000 分类模型共用 `wangxu_musa`。依赖版本见 [wangxu_musa.yml](wangxu_musa.yml)，模型与环境的对应关系见 [model_environment.csv](model_environment.csv)。目标平台为 Linux x86-64、Python 3.10.22、MTT S5000 和 MUSA SDK 5.2.0，宿主机需安装兼容的驱动。

## 创建环境

在已安装 Conda 的机器上，从仓库根目录执行。若 Bash 尚未配置 Conda，将本机 Conda 安装目录的 `condabin` 加入 `PATH`，再运行以下命令。

从[摩尔线程官方 Python 包索引](https://dl.mthreads.com/repo/api/pypi/pypi/simple)准备 Linux x86-64、CPython 3.10 的三个 wheel：

- `torch==2.11.0.post2+musa5.2.0`
- `torch-musa==2.11.0.post2+musa5.2.0`
- `torchvision==0.26.0.post2+musa5.2.0`

将 `PIP_FIND_LINKS` 设置为保存这三个 wheel 的实际目录。其余 pip 依赖由可访问的 pip 供应源提供。也可用 `pip download --no-deps` 从上面的官方索引预先获取 wheel。

```bash
export PIP_FIND_LINKS=/path/to/musa-wheels
conda env create --name wangxu_musa_repro \
  --file classification/wangxu/environment/wangxu_musa.yml
```

在已有可用 `wangxu_musa` 环境的同平台机器上，可以用 `conda create --name wangxu_musa_repro --clone wangxu_musa` 快速复用。克隆结果取决于来源环境。

## 激活环境

```bash
eval "$(conda shell.bash hook)"
conda activate wangxu_musa
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
test -d "$MUSA_HOME/lib" &&
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$MUSA_HOME/lib"
```

如果使用刚按清单创建的环境，将激活命令中的 `wangxu_musa` 换成 `wangxu_musa_repro`。SDK 安装在其他位置时，在执行上面的命令前把 `MUSA_HOME` 指向实际 SDK 根目录。动态库路径按本次激活的环境和 SDK 计算。

## 检查环境并运行模型

```bash
python -B - <<'PY'
import torch
import torch_musa

assert torch.musa.is_available(), "MUSA 设备不可用"
sample = torch.tensor([1, 2], device="musa", dtype=torch.float32)
assert (sample + 1).cpu().tolist() == [2, 3]
print(torch.musa.get_device_name(0), torch.__version__, torch_musa.__version__)
PY
```

从仓库根目录执行目标模型 README 中的推理和评分命令。权重、数据、参数和结果目录均按模型 README 指定。

## 依赖说明

- MobileNetV3、使用 timm 的模型和部分标签模型使用清单中的 `timm==1.0.22` 与 MUSA 版 `torchvision`。
- MambaVision 使用 `einops==0.8.1` 和模型目录里的 PyTorch/MUSA selective scan 实现。
- PyArrow 用于 Parquet 数据，SciPy 用于 AADB 的原始 MAT 标注。早期 AI-image-detector 运行记录的 PyArrow 版本为 19.0.0，当前共享清单固定为 25.0.1。Camie 早期摘要仅记录了部分框架版本。

## 重建验证

2026 年 12 月 3 日在 S5000 上用这份 YAML、固定的摩尔线程 wheel 和独立 Conda 路径重建成功。已核对 57 项 pip 固定版本，`pip check` 通过；按上面的方式激活后识别到 MTT S5000，FP32 运算通过。

## A100 归档分类项目复跑

本批复用已有的 `wangxu_musa.yml`。实际依赖版本写入每次正式结果的 `summary.json`。

批大小、预热、预处理和精度根据各模型 A100 归档运行记录确定。Parquet 使用既有 PyArrow，按归档的样本顺序和标签校验。模型与运行环境见 `model_environment.csv`。

<!-- wx-isolated-yolo-h5-start -->
## YOLO 与 H5 的独立 Python 环境

这两个项目使用 `wangxu_musa_yolo_h5_overlay`。它以已有的 MUSA Python 3.10 环境为基础，
读取该环境的 PyTorch、TorchVision、Transformers 和 MUSA 动态库。新增包安装在独立
venv 的 site-packages 中。Ultralytics 8.4.155 与 A100 YOLO 归档版本一致。
H5 模型只需 h5py 3.16.0 读取权重，前向由 PyTorch/MUSA 执行。

从平台仓库根目录执行，先激活已有 `wangxu_musa`，再创建副本。
`WX_ISOLATED_ENV` 可指向另一个独立目录。

```bash
conda activate wangxu_musa
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
export WX_ISOLATED_ENV="${WX_ISOLATED_ENV:-$HOME/.local/share/wangxu-ml/envs/wangxu_musa_yolo_h5_overlay}"
python -m venv --copies --system-site-packages "$WX_ISOLATED_ENV"
"$WX_ISOLATED_ENV/bin/python" -m pip install --no-user --no-deps --require-hashes \
  -r classification/wangxu/environment/wangxu_musa_yolo_h5_overlay.txt
source "$WX_ISOLATED_ENV/bin/activate"
```

YOLO 的 OpenCV wheel 另外需要 Ubuntu 22.04 x86-64 的 `libGL.so.1`。
以下命令把三个有版本约束的库解包到 venv。YOLO 运行前执行最后一行。

```bash
native_cache=$(mktemp -d)
( cd "$native_cache" &&
  apt-get download libgl1=1.4.0-1 libglx0=1.4.0-1 libglvnd0=1.4.0-1 &&
  for pkg in libgl1 libglx0 libglvnd0; do
    dpkg-deb -x "${pkg}_1.4.0-1_amd64.deb" "$WX_ISOLATED_ENV/native-ubuntu22.04" || exit
  done )
export LD_LIBRARY_PATH="$WX_ISOLATED_ENV/native-ubuntu22.04/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
```

日常运行时先激活 MUSA 基础环境并设置上述动态库路径，再激活已建好的 venv。
模型专用命令见各自 README。实际依赖版本和 Python 路径记录在运行摘要中。
<!-- wx-isolated-yolo-h5-end -->
