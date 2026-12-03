# A100：football-players-detection v1 / valid

数据集完整ID：`roboflow-jvuqo/football-players-detection-3zvbc/1`，valid共38张、905个框、4类。

在A100 Linux终端执行，假设shenligong桶挂载于`/data`：

```bash
export BUCKET_ROOT='/data/model inference for GPU adaptation'
FOOTBALL_WORK=/workspace/football-a100-original A100_GPU=0 \
bash "$BUCKET_ROOT/detection/ludongxiao/models/uisikdag-football-players-detection/sources/run_a100_original_valid.sh"
```

脚本保持原权重、原生四类、800×800、batch1、FP32、TF32关闭、20次预热排除与同步纯前向计时；使用同一未修改的检测评分器，指标显示六位小数。

Ultralytics8.0.25的[发布元数据](https://pypi.org/project/ultralytics/8.0.25/)限定Python>=3.7,<=3.11，因此不沿用NVIDIA镜像的Python3.12。脚本在工作目录创建独立Python3.10环境；缺少Python3.10时通过uv安装。固定PyTorch2.6.0+cu118/TorchVision0.21.0+cu118、NumPy1.26.4、OpenCV4.11.0.86、pycocotools2.0.11及Ultralytics8.0.25。容器的pip约束仅在独立环境安装命令中解除，系统Python及镜像包不修改。

运行前检查输入哈希、NumPy/PyTorch双向转换、CUDA传输、原生CPU NMS、COCO扩展，以及3张真实验证图的CPU/CUDA原始输出。通过后完整评测38张。

结果位于工作目录内模型的`result/a100_original_football_<UTC时间戳>/roboflow-football-players-detection-v1_valid/`，终端直接显示摘要。最新结果路径也记录于模型的`result/latest_a100_run.txt`。

脚本已做语法和入口检查，尚未在A100硬件上实测，不自动上传A100结果。S5000与A100的PyTorch版本不同；环境版本均记录，不属于只改变硬件的严格对照。
