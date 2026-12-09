# segformer-b3-fashion on S5000

Model sayeed99/segformer-b3-fashion, revision e2474a9e7643d349ac6c525549b736b736e7e216. FP32 inference on a single MUSA device; inference.py runs predictions and evaluation. The ATR author_seed42_holdout contains 107 images.

This is an external proxy, not the 47-class native Fashion benchmark: nine semantically related categories are mapped (hat, sunglasses/glasses, skirt, pants, dress, belt, shoes, bag and scarf). All ground-truth pixels outside these categories are ignored, so false positives outside evaluated regions are not penalized and AP may be optimistic. COCO class-region Mask AP uses fixed confidence 1, and is not instance-detection AP. Full mapping and counts are in run_record.json and summary.json.

Run using /home/ecs-user/.venvs/wk-musa-s5000, set LD_LIBRARY_PATH to its lib plus /usr/local/musa/lib, and select one GPU through MUSA_VISIBLE_DEVICES. Timing measures synchronized model forward only after warmup. Results are in result/.
