# OneFormer ADE20K Swin-Tiny
Model: shi-labs/oneformer_ade20k_swin_tiny
Hugging Face revision: 05f2812b1eccf9909b3897777450f8d68148cafc
Dataset: shared ADE20K validation split, 2,000 paired RGB images and semantic masks.
Environment: /home/ecs-user/.venvs/wk-musa-s5000, using one visible MUSA device.
Entry point: inference.py; all masks, status, timing and evaluation outputs are saved in result/.
Metric: COCO Mask AP@[.50:.95] on per-image class-union semantic regions, ignore label 0 excluded, confidence fixed at 1.0. This is a derived class-region metric, not native instance AP. See result/comparison.json for A100/S5000 sources and timing scope.
