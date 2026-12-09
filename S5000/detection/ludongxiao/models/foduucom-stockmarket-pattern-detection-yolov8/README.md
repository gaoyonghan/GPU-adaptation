# foduucom-stockmarket-pattern-detection-yolov8

验证数据为 Roboflow Stock (`stock-pxex9`)（清洗后的 test）。模型入口读取 `inference/entrypoint.json` 中的原生推理参数，输出至本模型的 `result/`。

```bash
# 从 Git 仓库的 S5000/ 目录执行，按实际空闲卡修改编号。
python detection/ludongxiao/models/foduucom-stockmarket-pattern-detection-yolov8/inference.py --gpu 0 --mode smoke
```

参阅[检测任务说明](../../../README.md)导入镜像和设置挂载。权重和配套资源来自准备好的部署目录下 `detection/ldx/models/foduucom-stockmarket-pattern-detection-yolov8/`，容器以只读方式挂载。

S5000 运行所用权重来自部署目录下 `detection/ldx/models/foduucom-stockmarket-pattern-detection-yolov8/weights/`。从 Git 仓库的 `S5000/` 目录按[检测任务说明](../../../README.md)设置资产根目录并运行。
