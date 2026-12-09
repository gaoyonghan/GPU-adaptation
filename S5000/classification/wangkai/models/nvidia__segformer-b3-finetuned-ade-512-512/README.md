# SegFormer B3 ADE20K

Model: nvidia/segformer-b3-finetuned-ade-512-512; revision a820c29fc1e53723079d94ca0e09a14d2657fae6; pytorch_model.bin SHA-256 31d778ef37ffcb5fad6f8d4a41a6cb15e0f1eafac38077e5ba3aa7a5b55b5c33.

The inference.py entry point uses the shared ADE20K validation split: 2,000 image/annotation pairs and 150 classes. Original mask label 0 is ignored and labels 1–150 are shifted to 0–149. The model processor performs input preprocessing; logits are bilinearly resized to image size before argmax. The evaluation reports mIoU over nonzero-union classes, and writes masks, confusion matrix, summary, run record and status under result/.

Environment: wk-musa-s5000.txt; set MUSA_VISIBLE_DEVICES to one physical card, use musa:0, FP32, batch size 1. Timing measures synchronized model forward only and excludes warmup and preprocessing. Optional --limit runs a smoke check.
