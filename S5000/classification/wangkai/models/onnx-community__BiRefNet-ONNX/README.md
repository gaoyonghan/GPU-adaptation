# BiRefNet ONNX on S5000

Model onnx-community/BiRefNet-ONNX revision 534d3c82d3bb8b2f0867db6dfbc3a525b8e42f67. FP32 ONNX weights reside under weights/. inference.py runs the complete DIS5K DIS-VD 470-sample inference and COCO class-region Mask AP evaluation with one MUSA GPU; results are in result/.

The ONNX graph is converted to PyTorch with model-local onnx2torch. GatherND batch dimension and Split single-output support are supplied; integer Add and Clip inputs are made contiguous for MUSA. LayerNorm dimensions are inferred from checkpoint weights. TF32 is disabled. This is not ONNX Runtime MUSA. On one validation sample converted MUSA and ONNX Runtime CPU outputs had sigmoid mean absolute difference 1.45e-7 and 100% thresholded pixel agreement; this is limited validation.

RGB input is bilinearly resized to 1024 square and ImageNet-normalized. Apply sigmoid to logits, convert to 8-bit, bilinearly resize, and threshold >=128; GT threshold >127. Mask AP is a class-region proxy with constant score 1, not native instance AP. S5000 forward timing synchronizes MUSA around the converted graph and excludes transfers; A100 uses ONNX Runtime CUDA session timing, so latency is not strictly comparable. --limit runs a smoke test.
