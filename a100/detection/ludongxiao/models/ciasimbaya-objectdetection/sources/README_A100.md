# ciasimbaya/ObjectDetection：A100

数据：COCO2017 val2017，完整5000张、36781个标注、80类，与S5000基准一致。

在A100 Linux终端运行，桶挂载于`/data`：

```bash
export BUCKET_ROOT='/data/model inference for GPU adaptation'
A100_GPU=0 bash "$BUCKET_ROOT/detection/ludongxiao/models/ciasimbaya-objectdetection/sources/run_a100.sh"
```

默认工作目录`/workspace/ciasimbaya-a100`，共享COCO目录`/workspace/datasets/coco2017`，可通过`CIASIMBAYA_WORK`和`COCO2017_ROOT`指定。脚本按内容复制，不保留挂载目录的时间戳；校验模型、评分器、COCO原包、全部图片和标注，然后运行3张CPU/CUDA输出核验、5000张推理及统一评分。终端输出六位小数的AP、AP50、平均纯前向耗时。

继承当前镜像的CUDA PyTorch/TorchVision，在独立venv固定NumPy1.26.4、Pillow12.3.0、Transformers4.51.3、timm1.0.15、pycocotools2.0.11。安装约束仅作用于venv安装进程，原镜像框架版本不替换。FP32、batch1、TF32关闭、eager attention、原生DETR预处理/后处理、无NMS，与S5000协议相同。

结果在模型本地目录的`result/a100_coco2017_val_<时间戳>/`，最新路径存入`result/latest_a100_run.txt`。不自动上传A100结果。

脚本已做语法和入口检查，尚未在A100实测。PyTorch/CUDA与MUSA运行时不同，完整环境版本将保存于结果目录。
