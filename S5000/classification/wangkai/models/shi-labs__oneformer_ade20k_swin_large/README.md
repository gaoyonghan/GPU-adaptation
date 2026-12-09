# OneFormer ADE20K Swin-Large
Model: shi-labs/oneformer_ade20k_swin_large
Hugging Face revision: 4a5bac8e64f82681a12db2e151a4c2f4ce6092b2
Dataset: shared ADE20K validation split, 2,000 paired RGB images and semantic masks.
Environment: /home/ecs-user/.venvs/wk-musa-s5000, using one visible MUSA device.
Entry point: inference.py. It writes predictions, status, summary and mask AP under result/.
Metric: COCO Mask AP@[.50:.95] on per-image class-union semantic regions with ignored label 0 excluded and confidence fixed at 1.0. This is a derived class-region Mask AP, not native instance AP. See result/comparison.json for A100/S5000 sources and timing scope.
