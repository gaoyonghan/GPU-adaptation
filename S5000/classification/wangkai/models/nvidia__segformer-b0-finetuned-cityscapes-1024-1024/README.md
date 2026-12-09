# SegFormer B0 Cityscapes

Model: nvidia/segformer-b0-finetuned-cityscapes-1024-1024. Weights and preprocessing configuration are in weights/. Entry point inference.py runs the full semantic segmentation and evaluation workflow.

Dataset: shared Cityscapes official validation set, 500 images, evaluation_samples.jsonl. The 19 Cityscapes labelIds are mapped to train IDs 0–18; all other labels are ignored. Outputs are resized bilinearly to ground-truth resolution. Mean IoU averages classes with nonzero union. Masks, confusion matrix, run record, status and summary are saved to result/.

Environment: classification/wk/environment/wk-musa-s5000.txt. Select exactly one physical GPU using MUSA_VISIBLE_DEVICES. Use musa:0, FP32 and batch size 1. Synchronized forward timing excludes warmup, preprocessing, data loading and output resize. Use --limit for a partial check.
