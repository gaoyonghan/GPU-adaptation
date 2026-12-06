# SwinV2 ImageNet-1K evaluation


## Metric provenance and reproducible protocol

- Checkpoint: microsoft/swinv2-base-patch4-window12-192-22k, original 21,841-way classification head. No retraining or head replacement.
- Dataset: ImageNet-1K validation, 50,000 images, GT indices 0..999. This is not an ImageNet-22K image dataset. Default: ../../../../dataset/ILSVRC___imagenet-1k. Select one complete Arrow snapshot; do not concatenate duplicate/incomplete caches.
- Mapping: inference/map22kto1k.txt, from https://github.com/microsoft/Swin-Transformer/blob/main/data/map22kto1k.txt . Entry i selects the checkpoint output column corresponding to ImageNet-1K label i. Mapping is fixed for all images and independent of each image's GT.
- Prediction: logits_1k = logits_22k[:, mapping]; argmax(logits_1k) is compared against original 1K GT. No per-image GT filtering. The output tensor saved by this entry is the selected 1K logits.
- Primary metric: ImageNet-1K restricted Top-1. Public evaluate.py reports it as accuracy/top1_accuracy; Top-5 uses the same 1K candidates. protocol.json records the candidate space and mapping checksum. This is NOT 22K-open-set Top-1.
- Historical reference only: the old NPU run reported open-set Top-1=55.508% and restricted Top-1=82.442% on the same 50,000 images. These are different decision spaces, not a GPU/NPU precision gap. A new run must be scored; historical values are not guaranteed outputs.
- Timing: original full model forward uses device events. Selecting 1K columns and generating predictions happen after the forward event ends. Read forward_ms_per_image from inference_summary.json, not from offline scoring.
- Outputs: inference_output.json, logits.npy, predictions.csv, batch_timings.csv and scoring_bundle/{annotations,predictions,protocol}.json. Offline evaluation writes evaluation_summary.json and scoring_bundle/metrics.json.

Run from this model directory after activating the environment documented above:

```bash
python -B inference.py --dataset-root ../../../../dataset/ILSVRC___imagenet-1k --output-root result/restricted_1k_001
python -B ../../../evaluate.py --run-dir "$PWD/result/restricted_1k_001"
```

For a functional check add --max-samples 1 and choose another output directory. A single sample does not establish full-set accuracy. Existing result directories are never overwritten.
