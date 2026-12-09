# ONNX BEN2 on S5000

Model: onnx-community/BEN2-ONNX, revision c552aa82688edce09f0ac9d2e31ad53d9d629010. Weights and preprocessor configuration are in weights/. Entry point inference.py runs the complete DIS5K DIS-VD 470-image inference and class-region Mask AP evaluation on one selected MUSA device. Predictions and run metadata are in result/.

The published FP16 ONNX graph is converted by onnx2torch to PyTorch; the 24 com.microsoft::MultiHeadAttention nodes use a local MUSA-compatible attention implementation. Input is FP32 and weights retain ONNX FP16. This is not an ONNX Runtime MUSA execution provider. ONNX Runtime CPU vs converted MUSA was checked on one validation image: an initial fused attention adaptation failed validation on a second image. Explicit FP32 attention matmuls fixed the mismatch: on that image mean absolute difference 0.0004063 and thresholded pixel agreement 99.9528%. This is limited validation, not full numerical equivalence. A100 baseline uses ONNX Runtime CUDA, so accuracy and timing reflect both runtime and device differences.

Input is resized to 1024 square, RGB normalized with ImageNet mean/std. Output is converted to uint8 and bilinearly resized, threshold >= 128; GT is >127. COCO class-region Mask AP uses binary foreground masks, score 1.0, sample IDs in lexicographic order. Timing uses MUSA synchronization around the converted graph forward only; preprocessing, data load and transfers are excluded. The A100 ONNX Runtime session timing may include host/device transfer and CPU nodes, so timings are not strictly identical.

Run with wk-musa-s5000 environment and one physical GPU selected via MUSA_VISIBLE_DEVICES; see environment/onnx-ben2-extra.txt. Optional --limit checks a subset.
