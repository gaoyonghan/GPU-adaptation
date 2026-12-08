# morsetechlab/yolov11-license-plate-detection

从模型目录激活昇腾环境后运行。环境、数据范围、全量命令与实测记录见 [NPU_ADAPTATION.md](NPU_ADAPTATION.md)。

```bash
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/morsetechlab--yolov11-license-plate-detection/result/run_smoke
```

入口支持 `--show-command` 和 `--prepare-only`。新推理使用独立结果目录，全量默认 `result/run_910b_001`。
