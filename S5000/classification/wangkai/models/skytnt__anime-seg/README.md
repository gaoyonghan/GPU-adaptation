# skytnt__anime-seg on S5000

Model: https://huggingface.co/skytnt/anime-seg, native ISNet isnet_is checkpoint.

## Dataset and evaluation

Uses /home/ecs-user/model inference for GPU adaptation/dataset/ToonOut/evaluation_samples.jsonl (ToonOut validation, 123 image/mask pairs). The GT masks are grayscale matte labels and are binarized at 128. Predictions are thresholded at 128 and scored as one foreground region per image with COCO Mask AP @[.50:.95], constant score 1.0. This is the class-region Mask AP proxy, not native instance AP.

## Run

    cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/skytnt__anime-seg"
    MUSA_VISIBLE_DEVICES=5 LD_LIBRARY_PATH=/home/ecs-user/.venvs/wk-musa-s5000/lib:/usr/local/musa/lib /home/ecs-user/.venvs/wk-musa-s5000/bin/python inference.py --device musa:0 --img-size 1024

Results, masks, prediction manifest, and timing are written to result/toonout_validation_<timestamp>/. The final measured run here is toonout_validation_20261208_072359. Its one-sample warmup is excluded from synchronized forward timing.
