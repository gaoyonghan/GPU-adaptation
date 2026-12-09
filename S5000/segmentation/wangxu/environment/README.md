# 王旭的 S5000 图像分割环境

依赖清单记录 S5000 上实际使用的环境。环境从已有 MUSA 环境克隆并补充分割依赖。模型映射见 [model_environment.csv](model_environment.csv)。

在已装 MUSA 5.2 驱动的 Linux x86-64 机器上，按环境清单里的 Python 版本取得 torch、torch-musa 和 torchvision wheel。安装源见 [MUSA 基础环境说明](../../../classification/wangxu/environment/README.md)。将 PIP_FIND_LINKS 设为本地 wheel 目录后执行。

~~~bash
env_name=wangxu_segmentation
# RF-DETR 使用 wangxu_segmentation_rfdetr，Granite 使用 wangxu_segmentation_geo
lock="segmentation/wangxu/environment/$env_name.yml"
work=$(mktemp -d)
awk -v pipfile="$work/pip.txt" '
  /^  - pip:$/ {reading_pip=1; next}
  reading_pip && /^      - / {sub(/^      - /, ""); print > pipfile; next}
  {reading_pip=0; print}
' "$lock" > "$work/conda.yml"
conda env create --file "$work/conda.yml"
conda activate "$env_name"
python -m pip install --no-deps --requirement "$work/pip.txt"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/local/musa/lib:$LD_LIBRARY_PATH"
python -B -c 'import torch, torch_musa, pycocotools; assert torch.musa.is_available(); print(torch.musa.get_device_name())'
~~~

RF-DETR 使用新版 Transformers 提供的模型类；Granite 的 TerraTorch 和 TorchGeo 依赖使用 Python 3.12。按导出清单安装整组 wheel，以复现记录的 MUSA 和 NumPy 版本。运行命令见各模型 README。每次正式运行保存实际依赖及 GPU 信息。
