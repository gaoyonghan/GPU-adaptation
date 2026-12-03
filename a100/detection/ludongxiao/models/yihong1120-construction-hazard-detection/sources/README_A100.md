# Construction-Hazard-Detection：A100

沿用现有S5000基准：作者YOLO26x原始权重，COCO2017 val2017全部5000张，Person单类11004个GT、2693张正图。
这是COCO person评分，不是作者原始Construction Hazard Detection数据集的11类评分。
FP32、batch1、640×640、TF32关闭、预热20次，YOLO26原生全11类top300，无额外NMS。
前向后仅选择Person类别。权重、预处理、类别映射、评分脚本及计时范围与S5000保持一致。

桶挂载在`/data`时执行：

```bash
bash '/data/model inference for GPU adaptation/detection/ludongxiao/models/yihong1120-construction-hazard-detection/sources/run_a100.sh'
```

可设置`BUCKET_ROOT`（包含model inference for GPU adaptation）、`HAZARD_WORK`、`COCO2017_ROOT`或`A100_GPU`。
默认工作目录`/workspace/construction-hazard-a100`，数据缓存`/workspace/datasets/coco2017`。
从桶中dataset/COCO2017复制官方验证图片压缩包及标注包，核验SHA256和所有5000张图片的CRC。
本地已有数据时复用并验证。复制不保留挂载文件系统时间或权限属性。
独立venv隔离容器系统包；pip调用清除外部constraint，固定torch2.6.0、torchvision0.21.0、CUDA11.8、NumPy1.26.4、OpenCV4.11.0.86、Ultralytics8.4.113及pycocotools2.0.11。
配对依据：[PyTorch官方安装指令](https://pytorch.org/get-started/previous-versions/#v260)。首次执行需要联网下载Python依赖。
运行前对3张真实COCO图片比较CPU/CUDA原生one-to-one密集输出，避开近似同分top300排序差异。
完成后自动输出6位小数的AP、AP50、平均纯前向耗时；本地模型目录result/latest_a100_run.txt指向实际结果目录。
执行脚本不写回桶中的S5000结果。
