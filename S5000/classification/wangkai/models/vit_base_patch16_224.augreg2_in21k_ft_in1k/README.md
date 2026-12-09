# timm ViT Base AugReg2 ImageNet classification on S5000

Source: https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k
Pinned revision: 063c6c38a5d8510b2e57df480445e94b231dad2c. Original model.safetensors and config.json stored in weights/. Repository metadata weights/source.json; pinned sizes/hashes inference/download_weights.py and weights/SHA256SUMS. Checkpoint SHA-256 32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b. Integrity is checked at each run. No other ViT checkpoint is substituted.

## Model and native preprocessing
Original timm vit_base_patch16_224, AugReg2 tag augreg2_in21k_ft_in1k, 1000-class head, token pooling. Downloaded pretrained_cfg passed explicitly to timm.create_model(pretrained=False); original Safetensors state loads strictly. Original forward is wrapped only to expose the shared logits interface. Fused attention is explicitly disabled to use eager PyTorch ops on MUSA; no quantization or mixed-precision conversion in the default FP32 run.
Native transforms from resolve_model_data_config/create_transform(is_training=False): RGB, bicubic resize and center crop to 224x224, crop_pct=0.9, mean/std [0.5,0.5,0.5]. No evaluation augmentation or manual size override is added. Actual data_config is saved per run.

## Dataset and labels
Shared dataset/imagenet-1k/val, hf_labels.csv and imagenet1k_synsets.txt. 50000 validation images, 1000 classes, 50 per class. Duplicate sample IDs, label bounds and canonical synset correspondence are checked. Dataset class order must equal timm ImageNetInfo canonical synsets. Annotation/class-list hashes are recorded and checked unchanged after inference; CPU preparation also verifies all 50000 image paths exist.

## Environment and execution
Existing /home/ecs-user/.venvs/wk-musa-s5000, timm 1.0.24 and Safetensors; no additional packages. Shared dependencies ../../environment/wk-musa-s5000.txt, model mapping ../../environment/model_environment.csv; actual versions result/preparation/environment.json. inference.py is the unified entry for all preprocessing, model inference, standard conversion and public scoring. Default paths derive from its location.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=6
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/vit_base_patch16_224.augreg2_in21k_ft_in1k"
python inference.py --device musa:0 --precision float32 --batch-size 32 --num-workers 8 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 32 --num-workers 8 --warmup-batches 2
```
Select one idle physical GPU; 6 is an example and is exposed as musa:0. Exactly one visible MUSA GPU is enforced. Default FP32, batch 32, workers 8. --limit creates a separately named smoke run.

## Outputs
Unique result/smoke_* and result/imagenet_val_* directories include predictions.jsonl, dataset_manifest.json, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. classification/evaluate.py is called automatically without changes; native Top-1 and Top-5 counts must agree with public metrics. Summary records model revision, precision, batch size, timm version, eager attention, preprocessing, elapsed/forward time, throughput and peak allocated GiB. Forward timing synchronizes MUSA and excludes warmup; loop time includes warmup, loading and writes.
CPU preparation checks are saved under result/preparation and are not S5000 accuracy/performance results. Formal GPU execution is left for the user.
