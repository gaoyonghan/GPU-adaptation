# CommunityForensics-DeepfakeDet-ViT on S5000

Model: https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT
Pinned corrected revision: ac6ee457bea904a373065754107451793b56db00.
Uses current top-level model.safetensors, NOT the archived model_legacy.safetensors. Original weights/configuration are under weights/; repository metadata: weights/source.json. Pinned file sizes and SHA-256: inference/download_weights.py, weights/SHA256SUMS. Weights are verified at each run. No remote repository code is executed.

## Architecture and preprocessing
Corrected ViT-Small: hidden size 384, 6 heads, intermediate size 1536, 12 layers, single classifier logit, 384x384 input.
The pinned preprocessor_config.json selects CLIPImageProcessor. AutoImageProcessor loads this class with the existing transformers 4.51.3; unlike old ViTImageProcessor, this class supports shortest_edge resize and center crop. CPU preparation independently checks non-square preprocessing against Pillow arithmetic. No shared-package upgrades are needed.
RGB -> bicubic resize shortest edge to 440 preserving aspect ratio -> center crop 384 -> rescale 1/255 -> normalize by CLIP mean [0.48145466,0.4578275,0.40821073] and std [0.26862954,0.26130258,0.27577711]. Never directly squash input to 384x384 or switch to an old ViTImageProcessor.

## Labels and dataset
Default shared input: dataset/CIFAKE/test-00000-of-00001.parquet, 20,000 labeled images (10,000 FAKE and 10,000 REAL), each 32x32. Parquet is streamed without extraction. Labels checked against Parquet metadata; shard hashes and scope saved for each run.
Source IDs FAKE=0, REAL=1 map to evaluation IDs REAL=0, FAKE=1. Native model has ONE logit, not a two-logit softmax head. P(FAKE)=sigmoid(z), P(REAL)=1-P(FAKE); FAKE iff P(FAKE)>0.5. At exact tie REAL wins. Binary ranking conversion does not modify the checkpoint or classifier head.
Upscaling CIFAKE does not create high-resolution forensic information. These results apply to CIFAKE, not all domains. Training overlap has not been audited.

## Environment and execution
Uses existing /home/ecs-user/.venvs/wk-musa-s5000; dependencies maintained in ../../environment/wk-musa-s5000.txt and mapped in ../../environment/model_environment.csv. Actual versions: result/preparation/environment.json. Exactly one MUSA GPU is required; use musa:0 after selecting one physical GPU. Dataset and results resolve relative to the model location.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/CommunityForensics-DeepfakeDet-ViT"
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2
```
GPU 5 is an example; select an idle card before running. The 32-image smoke subset may include just one true class, in which case ROC-AUC is null with an explicit status. The full balanced test supports ROC-AUC.

## Outputs
inference.py starts the complete preprocessing/inference/conversion/public evaluation workflow. Results stay in result/smoke_* or result/cifake_test_* unique subdirectories, including predictions.jsonl, dataset_manifest.json, run_record.json, run.log, status.json, summary.json, evaluation_summary.json, binary_metrics.json, and standardized_classification/{annotations,predictions,protocol,metrics}.json. Public classification/evaluate.py is called automatically. Binary metrics add ROC-AUC, average precision for FAKE, per-class reports and confusion matrix. Top-5 is not applicable to two classes. Forward timing synchronizes MUSA and excludes warmup; loop time includes warmup, data loading and output writes.
Preparation CPU checks are stored in result/preparation and are not GPU benchmarks. Formal GPU experiments are left for the user.
