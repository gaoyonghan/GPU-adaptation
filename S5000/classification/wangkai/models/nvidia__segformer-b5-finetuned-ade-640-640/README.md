# SegFormer B5 ADE20K

Model: nvidia/segformer-b5-finetuned-ade-640-640; revision 739f5d4692954e4a185eac280dec1ba5a7d52f1d; pytorch_model.bin SHA-256 a3dbf2d7a9912203078f304d88df8cfee9fd752ca2d2413f82036bdb02c5e7df.

The inference.py entry point uses the shared ADE20K validation split: 2,000 image/annotation pairs and 150 classes. Original mask label 0 is ignored and labels 1–150 are shifted to 0–149. The model processor performs input preprocessing; logits are bilinearly resized to image size before argmax. The evaluation reports mIoU over nonzero-union classes, and writes masks, confusion matrix, summary, run record and status under result/.

Environment: wk-musa-s5000.txt; set MUSA_VISIBLE_DEVICES to one physical card, use musa:0, FP32, batch size 1. Timing measures synchronized model forward only and excludes warmup and preprocessing. Optional --limit runs a smoke check.

The entry point additionally invokes inference/mask_ap.py using the locally bundled pycocotools 2.0.10. It reports constant-score COCO class-region Mask AP and saves mask_ap.json. This is a semantic class-union proxy, not native instance AP.
