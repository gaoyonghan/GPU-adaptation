# DINOv2 SkinDisease on S5000

Source: https://huggingface.co/Jayanth2002/dinov2-base-finetuned-SkinDisease
Pinned revision 96253b3322eb2ef178270bb22bf7bfb71354e312. Original config.json, preprocessor_config.json and pytorch_model.bin stored in weights/. Original repository metadata weights/source.json; file hashes in inference/download_weights.py and weights/SHA256SUMS. Checkpoint SHA-256 9107f296e77604842ee0edf9d42a2c7b403f0465ac3b02e4d32564abab9f692d. Integrity checked at each run. Original Dinov2ForImageClassification, weights_only=True and strict loading-info checks; all 31 outputs retained. No replacement head, remote custom code or masking of other prediction classes.

## Dataset scope and mapping
Shared dataset/ISIC2018 contains ISIC2018_Task3_Test_Input.zip and ISIC2018_Task3_Test_GroundTruth.zip. Read images and CSV directly from ZIPs without extracting or changing shared data. Every image ID must match exactly one one-hot annotation; duplicates/missing images and unexpected source composition are rejected. Source ZIP hashes, file sizes and scope are recorded.
Of 1512 test images, evaluate 1252 with these exact class-name mappings:
- MEL -> model 12 Melanoma: 171
- NV -> model 26 nevus: 909
- BCC -> model 0 Basal Cell Carcinoma: 93
- DF -> model 25 dermatofibroma: 44
- VASC -> model 30 vascular lesion: 35
Exclude AKIEC (43) and BKL (217), which combine diagnoses that cannot be mapped one-to-one to this 31-class head. These exclusions are recorded explicitly. All 31 predictions remain possible, and predictions outside the five ground-truth categories count as errors. This is a five-class subset benchmark, not full 31-class validation. The custom training data/modalities and overlap with these test images have not been established. Results do not establish clinical diagnostic performance.

## Native preprocessing
Downloaded BitImageProcessor: RGB, bicubic resize shortest edge to 256, center crop 224x224, rescale 1/255, ImageNet mean [0.485,0.456,0.406] and std [0.229,0.224,0.225]. The model config's image_size=518 is retained; DINOv2's native position-embedding interpolation handles the actual processor input. Do not force 518x518 or replace the downloaded processor. Eager attention is requested. Actual processor configuration is saved per run.

## Environment and run
Existing /home/ecs-user/.venvs/wk-musa-s5000, no added packages. Shared requirements ../../environment/wk-musa-s5000.txt; mapping ../../environment/model_environment.csv; actual versions result/preparation/environment.json. inference.py starts the complete model-specific workflow, format conversion and unchanged classification/evaluate.py. Defaults resolve from the script location.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=7
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/dinov2-base-finetuned-SkinDisease"
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2
```
Select one idle physical GPU; 7 is an example, exposed as musa:0. Exactly one visible MUSA GPU is enforced. Default FP32, batch 16. --limit applies after the five-class selection and creates a separate smoke run.

## Results
Unique result/smoke_* and result/isic2018_subset_* directories include predictions.jsonl, dataset_manifest.json, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. Public scoring is called automatically and checked against native Top-1/Top-5. Detailed metrics include the shared evaluator's macro-F1 over evaluated target classes; retain the 31-class prediction space and report the five-class subset explicitly. GPU-synchronized forward time excludes warmup, while total loop time includes warmup, loading and output writes. Throughput and peak allocated GiB are recorded.
CPU preparation checks under result/preparation cover strict loading, all 1252 image decodes/transforms, CPU forward for one image per evaluated class, worker spawning and public scoring. These are not GPU experiment results. Formal single-GPU execution is left to the user.
