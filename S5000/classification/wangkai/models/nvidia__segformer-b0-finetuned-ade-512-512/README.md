# SegFormer B0 ADE20K

Model nvidia/segformer-b0-finetuned-ade-512-512 pinned revision 489d5cd81a0b59fab9b7ea758d3548ebe99677da, safetensors SHA256 6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9.

Uses shared ADE20K 2000 validation images; 150 classes. Original label 0 ignored, labels 1..150 mapped to IDs 0..149. Resize logits bilinear to original resolution then argmax. mIoU averages nonzero-union classes. Model-specific semantic segmentation metric (not classification evaluate.py); Mask AP not computed. Predictions, status, run record, confusion matrix and metrics are stored under result/.

Shared environment wk-musa-s5000.txt. Set MUSA_HOME, LD_LIBRARY_PATH and exactly one MUSA_VISIBLE_DEVICES; run `python inference.py --device musa:0`, optional `--limit N`. Synchronized FP32 forward timing, single image batch.
