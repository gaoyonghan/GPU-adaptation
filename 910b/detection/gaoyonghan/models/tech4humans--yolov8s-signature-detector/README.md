# tech4humans/yolov8s-signature-detector

Use the Ascend 910B environment in [NPU_ADAPTATION.md](NPU_ADAPTATION.md).
Run from this model directory after activating the environment.

```bash
python inference.py --phase smoke --max-images 10 --output-root result/run_smoke_local
python ../../../evaluate.py --run-dir gaoyonghan/models/tech4humans--yolov8s-signature-detector/result/run_smoke_local
```

Choose a new run directory for every invocation. The default directories are
`result/run_smoke/` for smoke and `result/run_910b_001/` for full inference.
Use `--show-command` to inspect the command and `--prepare-only` to retry a
failed conversion in a matching completed native run. Weights reside under
`weights/`. The original Signature Detection test split is read from
`../../../../dataset/`; set `MODEL_DATASET_ROOT` to use another dataset root.
