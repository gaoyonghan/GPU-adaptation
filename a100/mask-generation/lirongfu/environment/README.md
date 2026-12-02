# mask-eval 环境

本目录记录掩码生成任务的 Python 3.10 依赖。`mask-eval.txt` 来自已完成 A100 测试的环境记录；`model_environment.csv` 指定本贡献者各模型使用的依赖文件。镜像构建状态见 `image_manifest.json`。

## 恢复与激活

掩码环境压缩包 `mask-eval.tar.gz` 保存在本目录。首次恢复时，Python 脚本会将 Python 环境解压到 `/opt/venvs/mask-eval`；目标目录已存在时不会覆盖。脚本只负责恢复，运行后退出，不会替当前终端激活环境。

```bash
# 1、进入掩码贡献者目录。
cd "/data/model inference for GPU adaptation/mask-generation/lirongfu"

# 2、首次部署/环境丢失时恢复；已有目标环境不会被覆盖。
/usr/bin/python3.10 environment/activate_venv.py venv

# 3、在当前终端手动激活 Python 环境和掩码设置。
source /opt/venvs/mask-eval/bin/activate
export PATH="/opt/node-v20.19.5/bin:$PATH"
export MASK_NODE_BINARY=/opt/node-v20.19.5/bin/node
source environment/activate.sh

# 4、回到项目根目录，确认设备和依赖。
cd ../..
python -c 'import torch,cv2; print(torch.cuda.is_available(),cv2.__version__)'
node --version
```

环境包解压前，确认 `/opt/venvs/mask-eval` 不存在或已由管理员安全移走；脚本不会覆盖现存目录。压缩包包含 Python 3.10 依赖及 OpenCV 4.11 无界面版本。Node.js 20.19.5 是独立运行时，不在 Python venv 压缩包中，需单独安装到 `/opt/node-v20.19.5`。主机还需要可用的 NVIDIA 驱动与 CUDA 设备。

`activate.sh` 设置离线加载、缓存目录、线程数和 CUDA 库搜索路径。`MODEL_CACHE_ROOT` 可指定缓存位置；默认放在用户缓存目录，不写入模型结果或数据集。它不会安装依赖或切换 Conda。

### 直接运行示例

完成上面的激活后，从项目根目录运行：

```bash
python -u mask-generation/lirongfu/models/facebook__sam-vit-base/inference.py \
  --device cuda --evaluate
```

模型批次、提示数量及视频推理策略沿用各自 `inference/config.json`，无需统一传入 `--batch-size`。

也可使用模型启动脚本：

```bash
bash mask-generation/lirongfu/environment/run.sh \
  facebook__sam-vit-base --device cuda --evaluate
```

## 从镜像构建

`Dockerfile` 不包含模型权重或数据。构建前必须提供经过项目批准、含 CUDA 12.6 开发工具链的 Ubuntu 22.04 基础镜像摘要。同时提供 Node.js 20+ 镜像摘要。

```bash
docker build -f mask-generation/lirongfu/environment/Dockerfile \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg NODE_IMAGE="$NODE_IMAGE" \
  -t gpu-adaptation-mask-eval:review .
```

构建成功后记录 `docker image inspect` 得到的镜像 ID/仓库摘要，写入 `image_manifest.json`。新机应拉取同一摘要，挂载项目到 `/workspace`，从 `/workspace` 执行以上命令。不能用可变的 latest 标签作为跨平台环境依据。
