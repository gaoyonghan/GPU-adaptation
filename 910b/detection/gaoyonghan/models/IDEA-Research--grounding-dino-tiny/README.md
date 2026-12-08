# IDEA-Research/grounding-dino-tiny

从本模型目录激活 NPU 环境后运行。环境、依赖和验证记录见 [NPU_ADAPTATION.md](NPU_ADAPTATION.md)。

```bash
python inference.py --phase smoke --output-root result/run_smoke
python ../../../evaluate.py --run-dir gaoyonghan/models/IDEA-Research--grounding-dino-tiny/result/run_smoke
```

默认全量输出目录是 `result/run_910b_001`。状态由 `inference_output.json` 记录。使用 `--show-command` 可查看本地命令。使用 `--prepare-only` 可转换所选阶段的现有原生输出。
