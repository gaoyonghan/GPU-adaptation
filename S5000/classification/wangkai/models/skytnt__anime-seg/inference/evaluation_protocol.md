# Evaluation protocol

- Dataset: ToonOut validation (123 paired samples).
- Model: native ISNetDIS, isnetis.ckpt, float32, input 1024 x 1024.
- Preprocess: RGB divided by 255; longest side resized to 1024 using bilinear interpolation; centered zero padding; output cropped and resized to original dimensions.
- GT alpha: grayscale threshold >= 128.
- Predicted matte: threshold >= 128.
- Metric: COCO segmentation AP@[.50:.95], one foreground region per image, constant score 1.0.
- Ignored pixels: none.
- Runtime: one warmup image excluded; synchronized forward only is reported as per-image time; input decoding, resize, saving, and metric computation excluded.

The A100 record for this model used a distinct AnimeSeg validation split (460 samples) at input size 640. Its AP is reported separately and is not a paired hardware comparison against ToonOut.
