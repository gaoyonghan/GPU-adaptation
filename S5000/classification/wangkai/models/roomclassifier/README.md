# roomclassifier on S5000

Model: lazyturtl/roomclassifier. Revision: 9459b019773ca1279fe099c515762acf5e06b71e.
Actual checkpoint, processor and configuration are stored in weights/. Download/verification helper: inference/download_weights.py. SHA256SUMS records file hashes. No model source code is downloaded or executed.

## Dataset and label mapping
Shared input: dataset/house-rooms/House_Room_Dataset, with 5,250 labeled images.
Bathroom (606) -> 0 Bathroom; Bedroom (1248) -> 1 Bedroom; Dinning (1158) -> 2 DinningRoom; Kitchen (965) -> 3 Kitchen; Livingroom (1273) -> 5 Livingroom.
Class 4 Laundry room has no ground-truth images. All SIX model outputs remain eligible predictions. This is a five-category external folder evaluation, not a complete six-category test benchmark. Official split and overlap with training images are unknown. The model card's accuracy cannot be directly compared with this dataset.
A frozen list with per-image SHA-256 is stored in inference/house_rooms_manifest.csv. All 5250 files were checked with Pillow; images are rehashed during loading. Checkpoint class order is checked explicitly. AutoImageProcessor uses the downloaded preprocessing configuration.

## Environment and run
Use the existing wk-musa-s5000 environment, mapped in ../../environment/model_environment.csv. No additional installation required. Dependency list: ../../environment/wk-musa-s5000.txt. Actual versions: result/preparation/environment.json.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
# Choose one idle physical GPU using mthreads-gmi; 4 is an example.
export MUSA_VISIBLE_DEVICES=4
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/roomclassifier"
# Optional short GPU validation:
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --limit 32
# Full folder evaluation:
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4
```
Relative default dataset and result paths are resolved from inference.py, so execution from the project root is also supported. Exactly one visible MUSA GPU is required. Full evaluation checks 5,250 manifest rows; --limit creates a separately named smoke run.

## Outputs
inference.py runs the complete model-specific workflow, then writes the shared classification bundle and invokes classification/evaluate.py automatically. All outputs stay inside this model's result/ directory, in a unique house_rooms_* or smoke_* subdirectory.
Outputs include predictions.jsonl, dataset_manifest.json, run_record.json, run.log, status.json, summary.json, evaluation_summary.json, and standardized_classification/{annotations,predictions,protocol,metrics}.json. Top-1 and Top-5 are computed across all six outputs; detailed classification metrics are preserved. MUSA forward timing synchronizes the selected GPU and excludes warmup, while loop time includes warmup, data loading and output writes.
CPU preparation checks are stored under result/preparation and are not GPU experiment results. The final GPU experiment is left for the user to execute.
