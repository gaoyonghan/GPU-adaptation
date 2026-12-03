# A100：原始来源的60张验证集

在A100 Linux终端运行。假设shenligong桶挂载于`/data`，本地工作目录可写入`/workspace`：

```bash
export BUCKET_ROOT='/data/model inference for GPU adaptation'
export COURTSIDE_WORK='/workspace/courtside-a100-original'
export A100_GPU=0
bash "$BUCKET_ROOT/detection/ludongxiao/models/davidsv-courtside-computer-vision-v1/sources/run_a100_original_valid_v3.sh"
```

v3脚本复制权重、数据、源码和统一评分器到A100本地，建立继承系统包的独立venv。先通过包元数据记录已有torch/torchvision版本，避免在旧NumPy上初始化扩展；复用现有框架，固定NumPy1.26.4、OpenCV4.11.0.86、Ultralytics8.3.228和pycocotools2.0.11。保留镜像自身的依赖约束，不强制安装PyTorch2.6。启动推理前实际检查NumPy与PyTorch的双向转换、CUDA传输、CPU原生NMS和COCO mask扩展；通过后核对3张真实图的CPU/CUDA原始输出、完整推理60张并评分。
数据为`tennis-court-keypoints v1 / valid`：60张、474个GT、球场与网的8类。模型完整十类输出先执行原生NMS，再取这8类评分。FP32、batch1、640×640、TF32关闭，20次预热不计时，逐图同步CUDA统计纯前向；与本次S5000评测保持相同输入和协议。

旧`run_a100.sh`对应COCO2017二类历史评测。本次使用新脚本。

结果位于：

```text
/workspace/courtside-a100-original/detection/ldx/models/davidsv-courtside-computer-vision-v1/result/a100_original_sources_<UTC时间戳>/tennis-court-keypoints-v1_valid/
```

读最新摘要：

```bash
model='/workspace/courtside-a100-original/detection/ldx/models/davidsv-courtside-computer-vision-v1'
cat "$(cat "$model/result/latest_a100_run.txt")/summary.txt"
```

AP、AP50与平均纯前向耗时均显示小数点后六位。环境、逐图计时、预测、评分、CPU/CUDA核验和源码快照保存在结果目录。PyTorch使用当前NVIDIA镜像内的CUDA版本，与S5000的MUSA版PyTorch不同；运行后可据记录比较结果，不是仅硬件变量的严格对照。

新脚本仅做过语法和入口检查，尚未在A100硬件上实测。运行不会向存储桶自动写回结果。

NVIDIA 25.06镜像含PyTorch2.8.0a0，并通过`/etc/pip/constraint.txt`固定预装依赖。v1强装2.6会冲突；v2复用已有版本。依据：[NVIDIA 25.06官方说明](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-06.html)。

v2中未固定NumPy/OpenCV，用户环境解析到NumPy2.4.6后，容器内按NumPy1.x接口编译的PyTorch报`Numpy is not available`。v3固定兼容版本并补充实际转换检查。依据：[NumPy ABI问题说明](https://numpy.org/doc/stable/user/troubleshooting-importerror.html)。
