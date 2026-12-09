# SegFormer B1 ADE20K

Model: nvidia/segformer-b1-finetuned-ade-512-512; revision a775b4f5dcb2179e57006dca0e268281306412ef; pytorch_model.bin SHA-256 ac49bf62c8c0578dcf17ff048930b4f886ab0bc080d23f5591669afad5ddf7da.

The inference.py entry point uses the shared ADE20K validation split: 2,000 image/annotation pairs and 150 classes. Original mask label 0 is ignored and labels 1–150 are shifted to 0–149. The model processor performs input preprocessing; logits are bilinearly resized to image size before argmax. The evaluation reports mIoU over nonzero-union classes, and writes masks, confusion matrix, summary, run record and status under result/.

Environment: wk-musa-s5000.txt; set MUSA_VISIBLE_DEVICES to one physical card, use musa:0, FP32, batch size 1. Timing measures synchronized model forward only and excludes warmup and preprocessing. Optional --limit runs a smoke check.
