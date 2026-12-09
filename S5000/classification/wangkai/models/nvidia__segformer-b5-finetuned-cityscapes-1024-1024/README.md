# SegFormer B5 Cityscapes

Model: nvidia/segformer-b5-finetuned-cityscapes-1024-1024; revision 2c6f153e4c23c229e2fa2b188eb250607e030cd8; pytorch_model.bin SHA256 bdefc7b5bf4b548d347e6bcbe3ab1a0ff4370047211ae9e56c9e53dfb1f78033.

Entry point inference.py runs preprocessing, single GPU inference and evaluation on 500 Cityscapes val images from evaluation_samples.jsonl. The 19 Cityscapes labelIds are mapped to train IDs 0–18 and all other labels are ignored; logits are bilinearly resized to ground truth resolution. Mean IoU averages nonzero-union classes. Results, masks, confusion matrix and run status are written under result/.

Environment: wk-musa-s5000.txt; choose exactly one card using MUSA_VISIBLE_DEVICES and use musa:0. FP32, batch size 1; synchronized forward timing excludes warmup and preprocessing. --limit runs a small check.

The entry point additionally calculates COCO class-region Mask AP using pycocotools 2.0.10, saving mask_ap.json. Scores are constant 1.0; this is a semantic class-union proxy rather than native instance AP.
