# UPerNet ConvNeXt Small on S5000

Model openmmlab/upernet-convnext-small revision 550b68d291f9a7e4874065c6eec0676b2ba821e6. FP32 checkpoint and processor are in weights/. inference.py runs model inference and class-region Mask AP evaluation on ADE20K validation (2000 images) on one MUSA GPU. Outputs and timing are in result/.

The dataset label 0 is ignored; labels 1..150 map to model IDs 0..149. Logits are bilinearly resized to original image size before argmax. Mask AP uses COCO segmentation AP with per-image class-union masks, ignored pixels removed and constant scores; it is a semantic class-region proxy, not native instance AP. Time is synchronized model forward only and excludes warmup, preprocessing, transfers and postprocessing.

Run: export MUSA_VISIBLE_DEVICES=4; export LD_LIBRARY_PATH=/home/ecs-user/.venvs/wk-musa-s5000/lib:/usr/local/musa/lib:$LD_LIBRARY_PATH; /home/ecs-user/.venvs/wk-musa-s5000/bin/python inference.py. Add --limit 2 for a smoke run.
