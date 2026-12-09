# apple/coreml-FastViT-T8 on S5000

Source: https://huggingface.co/apple/coreml-FastViT-T8
Pinned revision and upstream metadata: weights/source.json; integrity: weights/sha256.json.
Original ML Program model and FP16 blob are retained in weights/FastViTT8F16.mlpackage.

## Execution and limits
inference.py executes preprocessing, the original MIL operations via PyTorch/MUSA, Top-1/Top-5 output conversion and classification/evaluate.py. No alternate PyTorch checkpoint is used. Default precision float16 preserves FP16 tensor operations; float32 is an explicitly promoted variant. This is a custom MIL execution adapter, NOT Apple Core ML runtime; no numerical equivalence to Apple runtime has been established. The fixed batch-1 graph defaults to batch 1. Experimental batching expands only the batch dimension in reshape.
Preprocessing is RGB, bicubic resize shorter side to 256 and center crop 256, raw 0..255 pixels. Mean/std normalization is already inside the graph. External crop choice affects measured accuracy. CPU preparation checks passed on 4 labeled images and the shared evaluator; GPU operators and full-dataset accuracy remain unverified until execution.

## Environment
Use /home/ecs-user/.venvs/wk-musa-s5000.
Model-local parser installation (already prepared):
```bash
python -m pip install --no-deps --target inference/runtime coremltools==8.3.0 protobuf==4.25.8
```
Shared MUSA environment requirements: ../../environment/wk-musa-s5000.txt. Additional parser pins: ../../environment/coreml-fastvit-t8.txt. Actual versions captured in result/preparation/environment.json.

## Run
```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=4
python inference.py --device musa:0 --precision float16 --batch-size 1 --num-workers 4
```
Choose one idle physical GPU with mthreads-gmi. A short GPU validation can use --limit 32. The default input is dataset/imagenet-1k/val, with the 50,000-image hf_labels.csv and canonical synsets. All paths resolve from the model location.
Each invocation creates a unique result/imagenet_val_* (or smoke_*) directory. Outputs: predictions.jsonl, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. Forward timing synchronizes MUSA and excludes warmup; accuracy values and preprocessing apply to this adapter, not a claim of original Core ML accuracy. CPU preparation outputs reside in result/preparation only.
