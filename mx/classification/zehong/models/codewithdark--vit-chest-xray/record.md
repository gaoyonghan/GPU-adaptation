# Adaptation verification: 2026-11-30

Existing shared environment reused without installing or upgrading packages. This validates inference and scoring in that environment; clean installation was not tested.

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd "/aoss/model inference for GPU adaptation/classification/zehong/models/codewithdark--vit-chest-xray"
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/zehong/models/codewithdark--vit-chest-xray/inference.py' --output-root result/env_test --max-samples 1
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/evaluate_multilabel.py' --run-dir '/aoss/model inference for GPU adaptation/classification/zehong/models/codewithdark--vit-chest-xray/result/env_test'
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/zehong/models/codewithdark--vit-chest-xray/inference.py' --output-root result/full
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/evaluate_multilabel.py' --run-dir '/aoss/model inference for GPU adaptation/classification/zehong/models/codewithdark--vit-chest-xray/result/full'
```

## Full validation result

```json
{
  "inference": {
    "model_id": "codewithdark/vit-chest-xray",
    "sample_count": 234,
    "device": "cuda:0",
    "device_name": "NVIDIA A100-SXM4-40GB",
    "precision": "float32",
    "amp": false,
    "tf32_hf32": false,
    "batch_size": 64,
    "num_workers": 8,
    "warmup_steps": 3,
    "pin_memory": false,
    "forward_seconds": 0.5827469024658203,
    "forward_ms_per_image": 2.490371378059061,
    "end_to_end_seconds": 25.293496325612068,
    "timing_scope": "Device events around model forward only; excludes warmup, transfer, sigmoid and scoring",
    "end_to_end_scope": "Data iteration, preprocessing, transfer, forward and collecting predictions; excludes loading, warmup and serialization",
    "peak_memory_allocated_bytes": 894959616
  },
  "metrics": {
    "task": "multi_label_classification",
    "sample_count": 234,
    "num_labels": 5,
    "correct_label_count": 1155,
    "total_label_count": 1170,
    "metrics": {
      "label_accuracy": 0.9871794871794872,
      "subset_accuracy": 0.9401709401709402,
      "micro_f1": 0.9604221635883905,
      "macro_f1": 0.9283392992734418
    },
    "per_label": [
      {
        "id": 0,
        "name": "Cardiomegaly",
        "positive_support": 68,
        "accuracy": 0.9786324786324786,
        "precision": 0.9565217391304348,
        "recall": 0.9705882352941176,
        "f1": 0.9635036496350365
      },
      {
        "id": 1,
        "name": "Edema",
        "positive_support": 45,
        "accuracy": 0.9871794871794872,
        "precision": 0.9772727272727273,
        "recall": 0.9555555555555556,
        "f1": 0.9662921348314607
      },
      {
        "id": 2,
        "name": "Consolidation",
        "positive_support": 33,
        "accuracy": 0.9914529914529915,
        "precision": 0.9696969696969697,
        "recall": 0.9696969696969697,
        "f1": 0.9696969696969697
      },
      {
        "id": 3,
        "name": "Pneumonia",
        "positive_support": 8,
        "accuracy": 0.9871794871794872,
        "precision": 1.0,
        "recall": 0.625,
        "f1": 0.7692307692307693
      },
      {
        "id": 4,
        "name": "No Finding",
        "positive_support": 38,
        "accuracy": 0.9914529914529915,
        "precision": 1.0,
        "recall": 0.9473684210526315,
        "f1": 0.972972972972973
      }
    ]
  }
}
```
