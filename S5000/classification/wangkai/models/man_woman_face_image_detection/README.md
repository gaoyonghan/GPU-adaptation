# man_woman_face_image_detection on S5000

Model: https://huggingface.co/dima806/man_woman_face_image_detection
Pinned revision: ecab7935ec1df4243f7832b87df94b4cd1530502.
Original root model.safetensors, config.json and preprocessor_config.json are in weights/.
SHA256SUMS verifies the files; intermediate training checkpoints are not used.
Original model card is preserved in inference/upstream/.

## Shared environment and one-GPU command

Uses ../../environment/wk-musa-s5000.txt and the contributor's existing environment.
No added dependency. Native transformers 4.51.3 ViTForImageClassification, torch-musa
2.11.0.post2+musa5.2.0, pyarrow 25.0.1 and Pillow 12.3.0.
Environment creation instructions are in ../../environment/README.md.

    source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
    export MUSA_HOME=/usr/local/musa
    export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
    export MUSA_VISIBLE_DEVICES=5
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    cd "/home/ecs-user/model inference for GPU adaptation"
    python -I -u classification/wk/models/man_woman_face_image_detection/inference.py --batch-size 32

Choose an available physical card. Exactly one GPU must be visible; logical device is musa:0.
Default FP32, batch 32, num-workers 0; eager attention, TF32 disabled.
--limit 33 is a small smoke test; omit it to evaluate all 10954 images.
Model code paths derive from __file__, with no dependency on another model directory.

## Dataset and scope

Uses dataset/FairFace/validation-00000-of-00001-951dbd63c8724ee1.parquet.
Only this root parquet is read; identical 0.25/ copy is excluded.
Original gender annotations: 0 Male (5792) -> model 0 man;
1 Female (5162) -> model 1 woman. All 10954 validation images are included.
No age, race or other annotations are used. Source file SHA256 and size are pinned in
inference/dataset_snapshot.json and verified on every run.
Source row IDs and original labels form independent ground truth; predictions never supply labels.
Rows are interleaved deterministically so small smoke runs cover both classes.
This evaluates agreement with the dataset's binary annotations. Model training-data overlap is unknown,
and scores must not be equated with the model-card benchmark.

## Native workflow

inference.py verifies/downloads weights, verifies dataset integrity and label counts,
decodes embedded RGB images, applies the original local AutoImageProcessor (224x224),
loads the native ViT classifier with complete checkpoint-key validation, runs inference,
preserves both class probabilities/ranking, converts output and calls classification/evaluate.py.
No classifier replacement, retraining or model-forward CPU fallback.
Top-5 is not applicable to this binary model. Native accuracy must equal public accuracy.
Preprocessing details and versions are recorded in summary.json.

## Outputs

All artifacts stay in this model's result/, under fairface_validation_*/ for full runs,
smoke_*/ for limited runs. Each contains predictions.jsonl, ground_truth_manifest.json,
summary.json, confusion_matrix.json, run.log, status.json, run_record.json,
inference_output.json, evaluation_summary.json and standardized_classification/
{annotations,predictions,protocol,metrics}.json.
Public metrics include accuracy, macro precision/recall/F1 and per-class support.
Forward timing synchronizes MUSA and excludes extra warmup passes.
Elapsed time includes warmup, preprocessing and prediction output; dataset validation
and public scoring have separate timing fields.
The full experiment is left to the user.
