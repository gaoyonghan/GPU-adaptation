# prithivMLmods/Food-101-93M on S5000

Source: https://huggingface.co/prithivMLmods/Food-101-93M
Pinned revision addcbf20006b2ec0eb1bdff313ef732cd8634f11. Original Safetensors checkpoint, config and processor are under weights/. Metadata weights/source.json; pinned sizes/hashes inference/download_weights.py and weights/SHA256SUMS. Checkpoint SHA-256 d7fae1d0598461e45f85f8f3b2f69cdfc51fec5536eb8f676c097dfb80520766. All files are verified before strict loading. Uses original SiglipForImageClassification with its 101-class head and eager attention; no alternate weights or remote custom code.

## Data and preprocessing
Shared dataset/Food-101 contains validation-00000-of-00003.parquet, validation-00001-of-00003.parquet and validation-00002-of-00003.parquet. 25250 labeled validation images, 101 classes with 250 per class. Embedded image bytes are streamed without extraction or modifying shared data. Every shard's metadata class names and all labels are validated; model/source labels map by exact class name via inference/label_mapping.json. Full row/class counts and selected scope are checked. Shard SHA-256 hashes are recorded; sources must remain unchanged during inference.
Original AutoImageProcessor selects SiglipImageProcessor: RGB, bilinear resize to 224x224, rescale 1/255, mean/std [0.5,0.5,0.5]. Softmax is applied once to 101 logits and Top-5 predictions are retained. Model-card report lists 750 samples per class, whereas this validation set has 250 per class; results are not directly interchangeable. Model training-data overlap has not been audited.

## Environment and execution
Uses existing /home/ecs-user/.venvs/wk-musa-s5000, with no added packages. Dependencies ../../environment/wk-musa-s5000.txt; mapping ../../environment/model_environment.csv; actual versions result/preparation/environment.json. Unified entry inference.py starts all model-specific steps and public evaluation; relative defaults resolve from its location.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/Food-101-93M"
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2
```
Choose one idle physical GPU; 5 is an example. Exactly one visible MUSA GPU is required and appears as musa:0. Defaults FP32, batch 16. --limit creates a distinct smoke run.

## Outputs
Unique result/smoke_* and result/food101_validation_* directories include predictions.jsonl, dataset_manifest.json, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. inference.py automatically calls the unchanged classification/evaluate.py and checks both Top-1 and Top-5 against native counts. Macro-F1 and per-class metrics are retained. Summary records revision, precision, batch size, input processing, elapsed/forward times, throughput and peak allocated GiB. Forward time synchronizes MUSA and excludes warmup; loop time includes warmup, loading and output writes.
CPU preparation checks under result/preparation cover strict checkpoint loading, all 101 label names and full 25250 label rows, CPU forward on four images spanning all three shards and public scoring. They are not GPU experiment results. Formal single-GPU execution is left to the user.
