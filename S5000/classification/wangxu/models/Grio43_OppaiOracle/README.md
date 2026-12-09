# Grio43/OppaiOracle

## Weights and environment

Use OppaiOracle V1.1 448px from https://huggingface.co/Grio43/OppaiOracle at revision `96992fa30568c386e9fe7c8a1a68f798a3202c09`. Check upstream files with `(cd weights && sha256sum -c model_files.sha256)` from the model directory. Load the published weights in FP32. See [the shared wangxu_musa environment](../../environment/README.md).

## Dataset

Use all 49,811 image records in the [shuttleai/danbooru_recent_50k release](https://huggingface.co/datasets/shuttleai/danbooru_recent_50k) at `046d59d6b30fee30136ca28fc22649477533adf2`. Image tar files and their SHA-256 inventory are in `dataset/danbooru_recent_50k/`. `general_tags.jsonl` records exact post IDs and general tags from the pinned annotation sources in `label_provenance.json`. The annotations are joined by numeric Danbooru post ID. Caption text shipped with the images is excluded from scoring.

## Run and score

From the platform root with `wangxu_musa` active:

**First run** when `result/run_001/` is available.

```bash
model_dir='classification/wangxu/models/Grio43_OppaiOracle'
run_dir="$PWD/$model_dir/result/run_001"
python -I -B "$model_dir/inference.py" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

**Rerun**. This command creates a new timestamped result directory and scores it after inference succeeds.

```bash
model_dir='classification/wangxu/models/Grio43_OppaiOracle'
run_dir="$PWD/$model_dir/result/full_s5000_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S_%N)"
python -I -B "$model_dir/inference.py" --output-dir "$run_dir" &&
    python -I -B classification/evaluate.py --run-dir "$run_dir"
```

Portability options are `--device`, `--data-dir`, `--weights-dir`, and `--output-dir`. `OPPAIORACLE_DEVICE` may select the GPU for the default command. Keep each new run in this model's `result/`. Inference handles data verification, in-tar image reads, annotated sample order, model preprocessing, and standardized output creation.

FP32, eager attention, batch 32, 4 workers, CPU thread settings 1/1, one warmup batch, AMP and TF32 disabled. Timings cover synchronized MUSA forward only. The result includes `summary.json`, log, source snapshot, ordered annotations and `standardized_multilabel/` probabilities and protocol. The task evaluator produces mAP, Micro-F1, and Macro-F1; the summary records mean forward ms/image.

## Interpretation

Evaluate exact general tags in the model vocabulary, excluding PAD and UNK. Unmarked model tags count as negative. F1 uses the fixed threshold from the released checkpoint rather than a threshold fitted on these images. mAP and Macro-F1 average over tags with positive support. Training overlap is unverified. The scores describe this particular dataset release.

## S5000 verified run

Run: [result/run_002/summary.json](result/run_002/summary.json). All 49,811 images were inferred and scored. mAP 0.400445, Micro-F1 0.601391, Macro-F1 0.368801, mean forward 24.4977 ms/image. The [acceptance record](result/run_002/acceptance.json) records every checklist item. Use a new output directory for each rerun.
