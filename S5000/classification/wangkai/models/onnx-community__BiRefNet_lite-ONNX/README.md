# BiRefNet lite ONNX on S5000

Model: onnx-community/BiRefNet_lite-ONNX revision de15b22ba131738a16dff04aab8bdf8dc32e3ac1. The FP32 ONNX checkpoint and preprocessor config are under weights/. inference.py is the full single-MUSA-GPU inference and DIS5K DIS-VD 470-image evaluation entry point. Results and binary masks are written to result/.

The ONNX graph is converted to PyTorch by the locally patched onnx2torch package under inference/vendor, using MUSA GatherND, Split, LayerNorm, integer Add/Clip fixes and TF32 disabled. This is not an ONNX Runtime MUSA provider. On the second validation sample the converted MUSA binary mask agreed with ONNX Runtime CPU on 99.9999859% of pixels; this checks only one sample.

Preprocessing: RGB, 1024x1024 bilinear resize, ImageNet mean/std. Output sigmoid, uint8 conversion and bilinear resize; threshold at 128. Ground truth threshold >127. The COCO Mask AP is a binary class-region proxy, using one mask per image and constant score 1; it is not native instance segmentation AP. GPU forward timing synchronizes around model execution and excludes image preprocessing and transfers. Compare A100 latency only after checking its timing scope.

Example: export MUSA_VISIBLE_DEVICES=4; export LD_LIBRARY_PATH=/home/ecs-user/.venvs/wk-musa-s5000/lib:/usr/local/musa/lib:$LD_LIBRARY_PATH; /home/ecs-user/.venvs/wk-musa-s5000/bin/python inference.py
