# EVA02-Large CLIP 336 fine-tuned on iNaturalist 2021

Model: https://huggingface.co/timm/eva02_large_patch14_clip_336.merged2b_ft_inat21
Pinned revision: e3840d8ba7d93092d9c23dfb02b5df5d30917f79.
Original config.json and model.safetensors are in weights/, verified by SHA256SUMS.
The upstream model card is preserved in inference/upstream/README.md.
The native timm architecture eva02_large_patch14_clip_336 and original 10000-class head are preserved.
Weights are loaded strictly; no training, class-head replacement or restricted-logit evaluation.

## Environment and one-GPU command

Uses the contributor's existing wk-musa-s5000 shared environment.
Dependency manifest: ../../environment/wk-musa-s5000.txt.
No new dependency or extra environment is required. Relevant versions:
timm 1.0.24, torch/torch-musa 2.11.0.post2+musa5.2.0, safetensors 0.8.0, Pillow 12.3.0.
Environment creation and activation are documented in ../../environment/README.md.

    source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
    export MUSA_HOME=/usr/local/musa
    export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
    export MUSA_VISIBLE_DEVICES=5
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    cd "/home/ecs-user/model inference for GPU adaptation"
    python -I -u classification/wk/models/eva02_large_patch14_clip_336.merged2b_ft_inat21/inference.py --batch-size 4

Select an available physical GPU. Exactly one device must be visible; the process uses logical musa:0.
FP32 is used with TF32 explicitly disabled. timm fused attention is disabled so native eager attention runs on MUSA.
Default num-workers is 0. No model-forward CPU fallback.
Default run evaluates all 880 selected images. --limit 23 is a smoke test covering all 22 species and a final partial batch.
Paths inside code derive from __file__, with no dependency on another model directory.

## Dataset and label mapping

Source: shared dataset/bioclip_meta_album/plantnet/, 25 species, 1000 images.
metadata.csv contains original class and filepath annotations.
Only 22 species have exact scientific-name matches to config.json label_names, giving 880 images (40 per species).
Mapping normalizes underscores to spaces and compares names case-insensitively; no guessed synonyms.
Excluded source classes: Anemone_nemorosa, Lavandula_angustifolia, Tagetes_erecta.
Pinned metadata hash, all 880 image hashes, class mapping and source labels are in inference/dataset_snapshot.json.
Every run checks source metadata, image hashes, scientific-name mapping and class counts.
Ground truth is from the source CSV and never inferred from predictions.
Species are interleaved deterministically so a 23-image smoke run covers every selected class.

The classifier still predicts across ALL 10000 native iNaturalist classes.
Predictions outside the 22 selected classes are preserved and count as errors.
Top-1 and Top-5 rankings are never recomputed after filtering classes.
Public macro metrics average over classes observed in the evaluated ground truth.

This is a local PlantNet overlap subset, not the official iNaturalist 2021 validation split.
Source images are 128x128, resized with the native model transform; image quality and domain differ from iNaturalist.
Training-data overlap is unknown. Subset scores must not be described as full iNaturalist benchmark results
or directly compared with the model-card Top-1/Top-5 figures.

## Native preprocessing

Original config evaluation preprocessing: 336x336, bicubic, crop_pct=1.0, center crop,
mean=[0.48145466,0.4578275,0.40821073], std=[0.26862954,0.26130258,0.27577711].
The image is decoded as RGB and processed with timm resolve_model_data_config(use_test_size=True) and create_transform.
The top-level num_classes=10000 is authoritative. The pretrained_cfg num_classes=768 describes CLIP pretraining,
so model construction explicitly sets the original fine-tuned head to 10000 and validates strict checkpoint loading.

## Unified workflow and outputs

inference.py verifies/downloads missing pinned files, validates source files, preprocesses, performs inference,
writes native Top-5 results, converts them to the project classification schema, and calls classification/evaluate.py.
Native Top-1/Top-5 counts must agree with public scoring.
All results stay inside this model's result/, under plantnet_overlap_*/ (or smoke_*/ with --limit):
- predictions.jsonl: native Top-5 IDs, scientific labels, probabilities and independent ground truth IDs
- ground_truth_manifest.json: source paths, source labels, image hashes and exact class mapping
- standardized_classification/: annotations.json, predictions.json, protocol.json, metrics.json
- summary.json: accuracy, public precision/recall/F1, timing, memory, versions, preprocessing and limitations
- evaluation_summary.json, inference_output.json, run.log, status.json, run_record.json

GPU-synchronized forward timing excludes extra warmup passes; elapsed timing includes warmup, image loading,
preprocessing and output. Initial dataset verification and public scoring have separate timing fields.
Preparation executes only small smoke tests; the user starts the complete 880-image experiment.
