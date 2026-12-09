# mattmdjaga/segformer_b2_clothes

Pinned revision 584abc1e1d260e23c0fc627c5217a09b2b461046. Original safetensors sha256 8f86fd90c567afd4370b3cc3a7e81ed767a632b2832a738331af660acc0c4c68.

Shared data: dataset/ATR author_seed42_holdout, 107 images and pixel masks, 18 classes. Native processor resizes to 512x512. Bilinear resize logits to original size before argmax. Ignore 255; background 0 retained. mIoU is computed over classes with nonzero union. Mask AP is not currently computed.

Use wk-musa-s5000 environment. Set LD_LIBRARY_PATH and select one GPU using MUSA_VISIBLE_DEVICES. Entry: python inference.py --device musa:0; optional --limit N performs smoke checks. Results and run records are under result/; time is synchronized FP32 model forward, excluding warmup. Class-mean probability is provided as auxiliary metadata; it is not per-mask AP confidence.
