# classification-eval 环境

本目录记录分类任务的 Python 3.10 依赖。`classification-eval.txt` 来自已完成 A100 测试的环境记录；`model_environment.csv` 指定本贡献者各模型使用的依赖文件。镜像构建状态见 `image_manifest.json`。

TensorFlow 2.15.1 使用 CUDA 12.2/cuDNN 8 构建，而 PyTorch 2.8 使用 cuDNN 9。当前部署将 `nvidia-cudnn-cu12==8.9.7.29` 单独安装到 venv 的 `tf-cudnn8/`，启动脚本优先搜索此目录；它不替换 PyTorch 的 cuDNN 9。重新创建环境时也要保留这一步。

## 恢复与激活

分类环境压缩包 `classification-eval.tar.gz` 保存在本目录。首次恢复时，Python 脚本会把环境解压到 `/opt/venvs/classification-eval`；目标目录已存在时不会覆盖。该脚本只负责恢复，运行后会退出，不激活当前终端。

```bash
# 1、进入分类贡献者目录。
cd "/data/model inference for GPU adaptation/classification/lirongfu"

# 2、首次部署/环境丢失时恢复；若目标环境已存在则只检查并跳过解压。
/usr/bin/python3.10 environment/activate_venv.py venv

# 3、在当前终端手动激活 Python venv 和分类任务设置。
source /opt/venvs/classification-eval/bin/activate
source environment/activate.sh

# 4、回到项目根目录，之后按 README 运行模型。
cd ../..
python -c 'import torch,tensorflow; print(torch.cuda.is_available(), tensorflow.config.list_physical_devices("GPU"))'
```

在首次恢复环境前，确认 `/opt/venvs/classification-eval` 不存在或已由管理员安全移走；脚本不会覆盖现存目录。环境归档包含 PyTorch cuDNN 9，并在 venv 内的 `tf-cudnn8/` 单独保存 TensorFlow 2.15.1 所需 cuDNN 8，两者共存不互相替换。该 Python 3.10 venv 仍依赖主机 NVIDIA 驱动及系统 CUDA 设备。

`activate.sh` 集中设置离线加载、缓存目录和框架开关。`MODEL_CACHE_ROOT` 可指定缓存位置；默认放在用户缓存目录，不写进模型结果或数据集。它不会安装依赖或切换 Conda。TensorFlow 模型使用兼容 Keras 设置。

### 直接运行示例

完成上面的激活后，从项目根目录运行：

```bash
python -u classification/lirongfu/models/Dewa__dog_emotion_v3/inference.py \
  --device cuda --batch-size 64 --evaluate
```

也可使用模型启动脚本：

```bash
bash classification/lirongfu/environment/run.sh \
  Dewa__dog_emotion_v3 --device cuda --batch-size 64 --evaluate
```

## 从镜像构建

`Dockerfile` 不包含模型权重或数据。构建前必须提供经过项目批准、含 CUDA 12.6 开发工具链的 Ubuntu 22.04 基础镜像摘要。

```bash
docker build -f classification/lirongfu/environment/Dockerfile \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  -t gpu-adaptation-classification-eval:review .
```

构建成功后记录 `docker image inspect` 得到的镜像 ID/仓库摘要，写入 `image_manifest.json`。新机应拉取同一摘要，挂载项目到 `/workspace`，从 `/workspace` 执行以上命令。不能用可变的 latest 标签作为跨平台环境依据。
