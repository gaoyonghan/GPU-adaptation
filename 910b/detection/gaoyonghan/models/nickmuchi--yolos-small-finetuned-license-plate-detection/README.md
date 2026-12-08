# nickmuchi/yolos-small-finetuned-license-plate-detection

环境、固定输入结果及全量命令见 [NPU_ADAPTATION.md](NPU_ADAPTATION.md)。从本模型目录激活环境后运行。

```bash
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/nickmuchi--yolos-small-finetuned-license-plate-detection/result/run_smoke
```

默认全量路径为 `result/run_910b_001`。可用 `--show-command` 查看实际命令。新推理使用独立结果目录。
