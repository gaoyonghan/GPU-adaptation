# SegFormer B1 Cityscapes

Model: nvidia/segformer-b1-finetuned-cityscapes-1024-1024; revision ec86afeba68e656629ccf47e0c8d2902f964917b; pytorch_model.bin SHA256 9a7c40538e41d92f93ad6501d54e6333833a1d96bda7b0906c7255240e927832.

Entry point inference.py runs preprocessing, single GPU inference and evaluation on 500 Cityscapes val images from evaluation_samples.jsonl. The 19 Cityscapes labelIds are mapped to train IDs 0–18 and all other labels are ignored; logits are bilinearly resized to ground truth resolution. Mean IoU averages nonzero-union classes. Results, masks, confusion matrix and run status are written under result/.

Environment: wk-musa-s5000.txt; choose exactly one card using MUSA_VISIBLE_DEVICES and use musa:0. FP32, batch size 1; synchronized forward timing excludes warmup and preprocessing. --limit runs a small check.
