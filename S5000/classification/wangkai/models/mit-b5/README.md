# nvidia/mit-b5 on S5000

Original Hugging Face classification checkpoint: https://huggingface.co/nvidia/mit-b5
Revision: 40357155205b036cf11b61f132d53d2f8861f170. Config, native preprocessing config and PyTorch weights are in weights/. Metadata: weights/source.json; pinned checksums: inference/download_weights.py and weights/SHA256SUMS. Weight integrity is verified at each run; PyTorch loading uses weights_only=True, no remote custom code.
Uses SegformerForImageClassification with the original 1000-class ImageNet head, not a semantic segmentation decoder.

## Dataset and preprocessing
Default dataset/imagenet-1k/val with 50000 validation images and 1000 classes, 50 per class. Labels: hf_labels.csv and imagenet1k_synsets.txt. Sample IDs, label bounds, duplicate entries and canonical synset ordering are checked. Label/class-list hashes are saved and verified unchanged after inference.
Native downloaded preprocessing is RGB -> bilinear resize to 512x512 -> rescale 1/255 -> ImageNet mean [0.485,0.456,0.406] and std [0.229,0.224,0.225]. No manual resize/crop override is added. This is the native repository's 512x512 protocol; results must not be directly compared with a reference using a different input-resolution/crop protocol. Actual processor configuration is recorded in each run.

## Environment and execution
Uses existing /home/ecs-user/.venvs/wk-musa-s5000, no package changes. Dependency list ../../environment/wk-musa-s5000.txt; model mapping ../../environment/model_environment.csv; actual versions result/preparation/environment.json. All paths derive from the model file, so inference.py works when called from the project root or model directory.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/mit-b5"
python inference.py --device musa:0 --precision float32 --batch-size 8 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 8 --num-workers 4 --warmup-batches 2
```
Choose one idle physical GPU; 5 is an example. Exactly one visible MUSA GPU is required, exposed as musa:0.

## Output
inference.py starts preprocessing, native model inference, standard output conversion and classification/evaluate.py. Unique result/smoke_* and result/imagenet_val_* subdirectories contain predictions.jsonl, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, dataset_manifest.json, status.json and run.log. Top-1/Top-5 and native prediction counts are checked against the shared scorer. Forward timing synchronizes the selected GPU and excludes warmup. Loop time includes warmup, data loading and output writing; throughput and peak allocated GiB are recorded.
CPU preparation records under result/preparation are not S5000 accuracy or performance results. The GPU experiment is left for the user to launch.
