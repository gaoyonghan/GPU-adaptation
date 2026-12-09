# microsoft/beit-large-patch16-512 on S5000

Source: https://huggingface.co/microsoft/beit-large-patch16-512
Pinned revision f03bc4a94ad012c74bdd32d80ec7169a751034f9. Original config.json, preprocessor_config.json and pytorch_model.bin stored in weights/. Repository metadata weights/source.json. Pinned file hashes in inference/download_weights.py and weights/SHA256SUMS. Checkpoint SHA-256: 7ddcb054b3520e99ba69fc0388e2efed760ce258fa15c1f1dde911dcaee9f5f5. File integrity is checked at every run. Uses original BeitForImageClassification, weights_only=True loading and strict loading-info validation. No random head initialization, quantization or remote custom code.

## Dataset and native processing
Default shared dataset/imagenet-1k/val, with hf_labels.csv and imagenet1k_synsets.txt next to it. 50000 validation images, 1000 classes, 50 per class. Duplicate names, target bounds and canonical synset IDs are validated. Annotation and synset hashes are recorded and verified unchanged after inference; preparation checks also verify all 50000 image paths exist and model labels match the canonical reference classifier.
Use the downloaded BeitImageProcessor config: RGB -> bilinear resize 512x512 -> rescale 1/255 -> mean/std [0.5,0.5,0.5]. do_center_crop=false, so the legacy crop_size=224 field is inactive. No 224x224 override is used despite older prose in the model card. Actual processor configuration is saved per run. Original model has a 1000-output classification head. Attention is explicitly eager for MUSA compatibility, without changing learned parameters.

## Environment and run
Uses existing /home/ecs-user/.venvs/wk-musa-s5000. No added packages or shared dependency changes. Requirements ../../environment/wk-musa-s5000.txt, model mapping ../../environment/model_environment.csv; actual versions result/preparation/environment.json. inference.py is the single entry for all data, model, output conversion and public scoring steps. Default paths derive from the script location.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/beit-large-patch16-512"
python inference.py --device musa:0 --precision float32 --batch-size 4 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 4 --num-workers 4 --warmup-batches 2
```
Select one idle physical GPU; 5 is an example. Exactly one visible MUSA GPU is enforced and exposed as musa:0. Defaults FP32, batch 4. --limit creates a separately named smoke run.

## Outputs
Unique result/smoke_* and result/imagenet_val_* directories contain predictions.jsonl, dataset_manifest.json, standardized_classification/{annotations,predictions,protocol,metrics}.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. The unchanged classification/evaluate.py is called automatically; native Top-1 and Top-5 counts must agree with public metrics. Summary records precision, batch size, revision, preprocessing, elapsed/forward times, throughput and peak allocated GiB. Forward timing synchronizes MUSA and excludes warmup; loop time includes warmup, image loading and writes.
CPU preparation checks are under result/preparation and are not GPU experiment results. Formal single-GPU execution is left for the user.
