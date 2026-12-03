# A100：VisDrone2019-DET / val

使用与S5000相同的原始权重、548张原图、38,759个GT、11类输出及统一评分脚本。
FP32、batch1、1280×1280、TF32关闭，首张预热20次，逐张同步计纯前向。
作者YOLO标签转换及COCO bbox maxDets100口径保持一致，非VisDrone官方挑战赛评测。

桶挂载在`/data`时执行：

```bash
bash '/data/model inference for GPU adaptation/detection/ludongxiao/models/dronefreak-visdrone-yolov8s/sources/run_a100_original_val.sh'
```

可设置`BUCKET_ROOT`（包括model inference for GPU adaptation的完整路径）、`VISDRONE_WORK`、`A100_GPU`。
默认复制到本地`/workspace/visdrone-a100-original`执行，复制不保留挂载文件系统的时间/权限属性。
独立venv隔离NVIDIA容器的系统包及pip约束，NumPy固定1.26.4、OpenCV4.11.0.86、Ultralytics8.4.155。
CUDA轮子固定[PyTorch官方配对](https://pytorch.org/get-started/previous-versions/#v260)：torch2.6.0与torchvision0.21.0、CUDA11.8。
首次执行需要下载Python依赖。先检查NumPy桥接、CUDA、CPU NMS及COCO扩展；再做3张CPU/CUDA原始输出校验。
结果在本地对应模型的result/新建目录，完成后自动显示AP、AP50与平均纯前向耗时，均保留6位小数。
`result/latest_a100_run.txt`保存实际结果路径。脚本不写回桶中S5000的评测结果。
