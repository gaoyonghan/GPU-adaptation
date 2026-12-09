# tue-mps/coco_panoptic_eomt_large_640

- Task: COCO panoptic model; evaluated as COCO instance segmentation on official COCO val2017 instance annotations.
- Dataset: `/home/ecs-user/model inference for GPU adaptation/dataset/COCO` (5,000 validation images).
- Checkpoint: Hugging Face revision `dcd130bed9b1ebda7041fd660fddb16f905b9c3b` under `weights/`.
- Entrypoint: `inference.py`; full inference and COCO evaluation launch from this file.
- Runtime: isolated Transformers 4.57.6 packages over the existing MUSA S5000 Python; see `classification/wk/environment/tue-mps-eomt.txt`.
- Device/config: one physical MUSA GPU (5 exposed as `musa:0`), FP16, batch size 4.
- Metric: COCO instance segmentation Mask AP (IoU 0.50:0.95); model COCO “thing” labels matched by category name.
- Mask protocol: each model query is evaluated as its own binary mask. The standard HF instance label-map postprocessor makes overlaps mutually exclusive, so it is not used for this instance AP run.
- Final S5000 result: **29.0211% Mask AP** on 5,000 images; see `result/metrics.json` and `result/full_run_corrected.log`.
- Timing: `metrics.json` reports 52.1616 s summed forward time and 282.9856 s pipeline time (decode, preprocessing, forward, independent masks and RLE; excludes COCO evaluation).
- Earlier exclusive-label-map output is retained with a `superseded_exclusive_mask_` filename prefix and is not the final metric.
