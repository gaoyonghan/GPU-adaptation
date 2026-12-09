# EVA02 Large 448 Merged-38M ft_in1k on S5000

Source: https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in1k
Pinned revision: ea94e94e83f0cd7b85ea088645765f3009627e6f.
Original model.safetensors and config.json are stored under weights/; repo metadata weights/source.json; checksums weights/SHA256SUMS and inference/download_weights.py. Original Safetensors SHA-256: b9c3383c9c36765fd2a1cca4ace182b3c7ca219b2b32d0e94953353796be4b30. This is an independent ft_in1k checkpoint, not the previously tested ft_in22k_in1k variant. No other model's weights or result files are reused.

## Model and preprocessing
Original timm eva02_large_patch14_448 architecture with 1000-class head and average pooling. The downloaded pretrained_cfg (tag mim_m38m_ft_in1k) is passed explicitly to timm; all state tensors load strictly. Native forward is wrapped only to provide the project's common logits interface. timm fused attention is explicitly disabled, using the ordinary eager attention path for MUSA compatibility. No quantization or alternate weights are used.
Original evaluation transforms are built with timm.resolve_model_data_config and create_transform(is_training=False): RGB, bicubic resize/crop for 448x448, center crop, crop_pct=1.0, CLIP mean [0.48145466,0.4578275,0.40821073] and std [0.26862954,0.26130258,0.27577711]. Actual data_config is saved per run.

## Dataset
Shared dataset/imagenet-1k/val, 50000 validation images, 1000 classes with 50 per class. The native hf_labels.csv and imagenet1k_synsets.txt are used. Every target/filename/synset and duplicate sample ID is checked. Class ordering must equal timm ImageNetInfo canonical synsets. Ground-truth and class-list hashes are recorded and checked unchanged after inference. Preparation checks also verify all 50000 image paths exist.

## Environment and run
Uses existing /home/ecs-user/.venvs/wk-musa-s5000, timm 1.0.24 and Safetensors. No new packages required. Shared dependencies ../../environment/wk-musa-s5000.txt, model mapping ../../environment/model_environment.csv; actual versions result/preparation/environment.json. Unified entry inference.py runs the complete workflow. Defaults resolve relative to its location.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/eva02_large_patch14_448.mim_m38m_ft_in1k"
python inference.py --device musa:0 --precision float32 --batch-size 4 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 4 --num-workers 4 --warmup-batches 2
```
Select one idle physical GPU; 5 is an example. Default FP32, batch 4; bfloat16/float16 variants are available through --precision and must be recorded separately from FP32 results. Exactly one visible MUSA GPU is required, exposed as musa:0.

## Results
Unique result/smoke_* and result/imagenet_val_* directories contain predictions.jsonl, dataset_manifest.json, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. inference.py automatically calls the unchanged shared classification/evaluate.py, then cross-checks Top-1 and Top-5 against native prediction counts. Summary records accuracy, forward time, throughput, peak allocated GiB, precision, model revision, timm version and preprocessing. Forward timing synchronizes MUSA and excludes warmup; loop time includes warmup, data loading and writes.
Preparation CPU checks are saved under result/preparation and are not GPU benchmarks. Formal GPU experiments are left for the user to execute.
