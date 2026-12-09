# YOLOv8m scene classification on S5000

Original checkpoint: https://huggingface.co/keremberke/yolov8m-scene-classification
Pinned revision 0384a0c2da66dc64b698762aa1d93a8827595c72. Original best.pt, config.json and upstream metadata are in weights/. File integrity is verified before loading. SHA256SUMS and inference/download_weights.py record pinned hashes.
Uses the original Ultralytics 8.0.20 ClassificationModel and its 64-output classifier. The source best.pt is a serialized full model; it is loaded on CPU after hash verification, converted from stored FP16 parameters to requested runtime precision, and moved to the selected MUSA device. No replacement classifier or external weights are introduced. The PyTorch forward is called directly rather than the old CUDA-only device selector in the high-level YOLO SDK.

## Dataset and labels
Shared input: dataset/indoor_scene/data-00000-of-00001.arrow. Embedded images and labels are read directly without extraction. Source schema has 67 label names, with 1558 test images actually spanning 51 classes. Model names are read from best.pt, not assumed by numeric position; source IDs are mapped by exact class names. The 3 metadata classes absent from the model (bar, bathroom, bedroom) have zero test samples. All 1558 images can be evaluated and all 64 model outputs are retained. 13 model classes have no ground-truth examples in this local snapshot. Training-image overlap is unverified.
Native preprocessing uses ultralytics.yolo.data.augment.classify_transforms(224): BGR image -> center square crop -> OpenCV INTER_LINEAR resize to 224 -> RGB CHW tensor /255 -> ImageNet mean/std normalization. A PIL RGB image is converted to BGR before this original transform. The original 8.0.20 classifier returns logits; softmax is applied once before Top-5 ranking.

## Environment
The existing /home/ecs-user/.venvs/wk-musa-s5000 provides MUSA PyTorch and common dependencies. Model-local original Ultralytics and dependencies are installed under inference/runtime. The entry configures its import path automatically. No shared PyTorch or other model environments are replaced.
Full environment record: ../../environment/wk-yolov8-scene.txt, including base wk-musa-s5000.txt and model-local yolov8-scene-extra.txt. Actual versions are recorded in result/preparation/environment.json.
To recreate only model-local dependencies, activate the existing base, change to the contributor environment directory, and run:
```bash
python -m pip install --no-deps --target ../models/yolov8m-scene-classification/inference/runtime -r yolov8-scene-extra.txt
```
Compatibility adjustment: runtime_support.py adds YOLO_CONFIG_DIR support to the model-local original library's USER_CONFIG_DIR assignment. It creates settings atomically with sync=false and model-local output paths. This changes configuration location only; model layers, math and transforms remain original. YOLO auto-install is disabled. No ultralyticsplus wrapper is required for the local best.pt.

## Run
```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/yolov8m-scene-classification"
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2
```
Select one idle physical GPU; 5 is an example. Paths derive from inference.py, so the entry may be called from the project root too. Defaults use the full 1558-image test split. --limit creates a separately named smoke run.

## Outputs and interpretation
inference.py runs data loading, native model preprocessing and forward, standard classification output conversion and classification/evaluate.py automatically. Unique result/indoor_scene_test_* or result/smoke_* directories contain predictions.jsonl, dataset_manifest.json, summary.json, evaluation_summary.json, run_record.json, run.log, status.json and standardized_classification/{annotations,predictions,protocol,metrics}.json. Top-1, Top-5 and detailed classification metrics are preserved. Macro-F1 follows the shared evaluator's evaluated-target-class convention. GPU-synchronized forward timing excludes warmup; total loop time includes warmup, image loading/preprocessing and writes.
The upstream config itself reports Top-1 0.02439 and Top-5 0.08216; do not assume this is a high-accuracy checkpoint or silently replace its weights. Actual S5000 results are only established after the user runs the experiment.
CPU preparation checks are under result/preparation, not counted as GPU experiments. They cover decoding/preprocessing all 1558 images, CPU forward on 4 samples, 2-worker spawn loading and public scoring. Formal GPU execution is left for the user.
