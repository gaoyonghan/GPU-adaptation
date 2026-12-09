# wanglab/MedSAM2

CVC-ClinicDB test: 61 image-mask pairs. Model: MedSAM2_latest.pt, original upstream SAM2 code. Single MUSA card, FP32. Ground truth bounding box prompts are generated from each mask; this is prompted evaluation and is not an automatic segmentation benchmark. Mask AP uses pycocotools COCO segmentation AP across IoU thresholds 0.50:0.95. Times include image encoding and mask decoding, excluding disk loading and metric calculation. See result/metrics.json.

Run: `MUSA_VISIBLE_DEVICES=5 LD_LIBRARY_PATH=/home/ecs-user/.venvs/wk-musa-s5000/lib:/usr/local/musa/lib /home/ecs-user/.venvs/wk-musa-s5000/bin/python inference.py`
