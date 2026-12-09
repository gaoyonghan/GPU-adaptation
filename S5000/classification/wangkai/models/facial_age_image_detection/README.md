# dima806/facial_age_image_detection on S5000

Original model: https://huggingface.co/dima806/facial_age_image_detection
Revision ad35933da48272de7295530766f3d6c56702eba8. Original Safetensors/config/processor under weights/, metadata source.json, hashes SHA256SUMS and inference/download_weights.py. Verified before loading; strict loading-info checks, original 23-class ViT head, eager attention, no remote custom code.

## Data and age mapping
Shared dataset/utkface/data-00000-of-00001.arrow: 23704 cropped face images, exact age labels 1..116. Only image and age fields are used; other demographic attributes are not used. Map integer age into all 23 native bins. Author notebook confirms 090 -> 81-90 and 091 -> 90+: https://www.kaggle.com/code/dima806/facial-age-years-detection-vit . Extracted original dictionary and provenance are saved in inference/age_mapping_provenance.json. Code verifies its mapping against every entry of the author dictionary. All ages 91+ use 90+; no 90-year-old images are excluded. This is an explicit inclusive-upper-bound grouping, not predicted exact-year regression.
Local data is marked train. Independence from model training/evaluation images is unverified; results describe this local snapshot, not an independent holdout or reproduction of model-card metrics. Source SHA-256 and mapped scope are recorded. Native preprocessing: RGB, bilinear resize 224x224, rescale 1/255, mean/std 0.5. Annotation mapping uses exact ages, not the dataset's separate coarse label field.

## Environment and run
Existing /home/ecs-user/.venvs/wk-musa-s5000; no added packages. Requirements ../../environment/wk-musa-s5000.txt, mapping ../../environment/model_environment.csv, actual versions result/preparation/environment.json. inference.py handles the complete loading, native inference, conversion and unchanged classification/evaluate.py. Defaults resolve from its own location.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/facial_age_image_detection"
python inference.py --device musa:0 --precision float32 --batch-size 32 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 32 --num-workers 4 --warmup-batches 2
```
Select one idle physical GPU; 5 is an example, exposed as musa:0. Exactly one visible MUSA GPU is enforced. --limit creates a separate smoke run.

## Results
Unique result/smoke_* and result/utkface_age_* directories contain predictions.jsonl, dataset_manifest.json, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. Public Top-1 and Top-5 are checked against native counts. Macro-F1/per-class reports are retained. GPU-synchronized forward time excludes warmup; loop time includes warmup, image loading and writes. Throughput and peak allocated GiB are recorded. CPU preparation checks cover all age mappings, boundary samples, strict model loading, multiworker loading and public scoring; they are not GPU experiments. Formal GPU execution is left for the user.
