# YOLOv10 源码加载

`inference/native/model_source.py` 按 `source_revisions.json` 校验随模型交付的 THU-MIG/yolov10 8.1.34 源码，然后将该目录加入当前进程的模块搜索路径。入口专用设备和计时实现位于 `inference/native/npu_runtime.py`。启动方式见 `NPU_ADAPTATION.md`。
