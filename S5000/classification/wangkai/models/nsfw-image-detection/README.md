# NSFW image detection on S5000

Model: https://huggingface.co/Ateeqq/nsfw-image-detection
Pinned revision: f85a76807532efa48a94d61a6055df556226ab0d
Native architecture: transformers.SiglipForImageClassification, original three-class head.
Original config, preprocessor_config and model.safetensors are in weights/.
SHA256SUMS records file verification. Upstream model card is preserved in inference/upstream/.
No training, model substitution, classifier replacement or label-logit suppression.

## Environment and execution

Uses the existing contributor environment wk-musa-s5000 and flat ../../environment/wk-musa-s5000.txt.
No additional dependencies were required. Key packages: transformers 4.51.3, torch/torch-musa
2.11.0.post2+musa5.2.0, pyarrow 25.0.1, Pillow 12.3.0.
Creation and activation commands are in ../../environment/README.md.

    source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
    export MUSA_HOME=/usr/local/musa
    export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
    export MUSA_VISIBLE_DEVICES=5
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    cd "/home/ecs-user/model inference for GPU adaptation"
    python -I -u classification/wk/models/nsfw-image-detection/inference.py --batch-size 32

Choose an available physical GPU before starting; exactly one must be visible.
The model uses logical musa:0. Default precision FP32, explicit TF32 disabled.
Attention uses native eager implementation for MUSA compatibility.
Default run covers all 11,103 eligible images; --limit 33 performs a smoke test only.
No model forward uses a CPU fallback. CPU handles image decode/preprocessing and scoring.

## Dataset, source labels and scope

Shared source: dataset/NSFW-MultiDomain-Classification/, five existing Parquet shards, 26,483 rows.
No shared dataset is rewritten or duplicated. Per-shard hashes are pinned in inference/dataset_snapshot.json.
Every run validates hashes, metadata, class counts and label order before inference.
Only porn (source ID 3, 5600 images) and neutral (source ID 2, 5503 images) are selected:
- porn -> model ID 1, nudity_pornography
- neutral -> model ID 2, safe_normal
Source IDs 0 anime drawing, 1 hentai and 4 sexy are excluded.
All THREE original model logits/probabilities and their native ranking are preserved.
A prediction of model ID 0 gore_bloodshed_violent counts as wrong on this subset.
No ground truth exists here for model ID 0; its recall cannot be evaluated.
This is a local two-label subset, not a verified official held-out test split.
Overlap with the model's original custom training data is unknown.
Subset results must not be presented as complete three-class performance or compared directly to model-card accuracy.
Top-5 is not applicable to a three-class model.

Samples have stable shard/row IDs and are deterministically interleaved across the two target labels.
The ground-truth manifest records source shard, global row, source label, mapped label, hashes and selection.
Truth is read from original source annotations, never generated from predictions.
Embedded image bytes are decoded to RGB; row-group cache avoids extracting shared images.

## Preprocessing and loading

Original SiglipImageProcessor from local preprocessor_config.json:
resize directly to 224x224 with bilinear resampling, rescale 1/255,
normalize mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5].
All checkpoint parameters load through the native class; missing, unexpected or mismatched keys fail.
The unified entry verifies/downloads missing pinned files, preprocesses, runs inference,
converts native three-class rankings and calls classification/evaluate.py.
No additional model-specific scoring command is required.
Paths inside code derive from __file__; there is no dependency on another contributor or model directory.

## Outputs

All outputs remain inside this model's result/. Each invocation creates nsfw_subset_*/
(or smoke_*/ with --limit), containing:
- ground_truth_manifest.json: source annotations, label mapping, file hashes and evaluated sample IDs
- predictions.jsonl: original three-class probabilities and ranking
- standardized_classification/: annotations.json, predictions.json, protocol.json, metrics.json
- summary.json and evaluation_summary.json
- run.log, status.json, run_record.json and inference_output.json

Public metrics include accuracy, macro precision/recall/F1 and per-class support.
Model postprocessing also writes confusion_matrix.json, with all three classes and independent source truth.
Public macro metrics use ground-truth-observed labels; the unsupported gore class is documented explicitly.
GPU-synchronized forward timing excludes extra warmup passes. End-to-end timing includes warmup,
row-group reads, image preprocessing and output; initial integrity checks and scoring are recorded separately.
Full subset experiment is left to the user; preparation runs only small smoke tests.
