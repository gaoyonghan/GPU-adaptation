# Adaptation verification: 2026-11-30

Existing shared environment reused without installing or upgrading packages. This validates inference and scoring in that environment; clean installation was not tested.

```bash
source /data/lijianxu/.env_tools/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/a100-g01-classification
cd "/aoss/model inference for GPU adaptation/classification/zehong/models/itsomk--chexpert-densenet121"
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/zehong/models/itsomk--chexpert-densenet121/inference.py' --output-root result/env_test --max-samples 1
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/evaluate_chexpert_auroc.py' --run-dir '/aoss/model inference for GPU adaptation/classification/zehong/models/itsomk--chexpert-densenet121/result/env_test'
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/zehong/models/itsomk--chexpert-densenet121/inference.py' --output-root result/full
/data/lijianxu/env/shared/a100-g01-classification/bin/python -B '/aoss/model inference for GPU adaptation/classification/evaluate_chexpert_auroc.py' --run-dir '/aoss/model inference for GPU adaptation/classification/zehong/models/itsomk--chexpert-densenet121/result/full'
```

## Full validation result

```json
{
  "inference": {
    "model_id": "itsomk/chexpert-densenet121",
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
    "forward_seconds": 0.28543871688842776,
    "forward_ms_per_image": 1.2198235764462724,
    "end_to_end_seconds": 14.091769773513079,
    "timing_scope": "Device events around model forward only; excludes warmup, transfer, sigmoid and scoring",
    "end_to_end_scope": "Data iteration, preprocessing, transfer, forward and collecting predictions; excludes loading, warmup and serialization",
    "peak_memory_allocated_bytes": 718170112
  },
  "metrics": {
    "task": "multi_label_classification",
    "protocol": "chexpert-auroc-v1",
    "sample_count": 234,
    "num_labels": 14,
    "metric_unit": "fraction",
    "metrics": {
      "mean_auroc_over_available_labels": 0.7602697850822058
    },
    "available_label_count": 13,
    "unavailable_label_count": 1,
    "status": "measured",
    "per_label": [
      {
        "id": 0,
        "name": "No Finding",
        "auroc": 0.8631847475832438,
        "status": "measured",
        "positive_count": 38,
        "negative_count": 196
      },
      {
        "id": 1,
        "name": "Enlarged Cardiomediastinum",
        "auroc": 0.44594495412844043,
        "status": "measured",
        "positive_count": 109,
        "negative_count": 125
      },
      {
        "id": 2,
        "name": "Cardiomegaly",
        "auroc": 0.7410524450744151,
        "status": "measured",
        "positive_count": 68,
        "negative_count": 166
      },
      {
        "id": 3,
        "name": "Lung Opacity",
        "auroc": 0.9022633744855967,
        "status": "measured",
        "positive_count": 126,
        "negative_count": 108
      },
      {
        "id": 4,
        "name": "Lung Lesion",
        "auroc": 0.1759656652360515,
        "status": "measured",
        "positive_count": 1,
        "negative_count": 233
      },
      {
        "id": 5,
        "name": "Edema",
        "auroc": 0.9024103468547913,
        "status": "measured",
        "positive_count": 45,
        "negative_count": 189
      },
      {
        "id": 6,
        "name": "Consolidation",
        "auroc": 0.9045680687471732,
        "status": "measured",
        "positive_count": 33,
        "negative_count": 201
      },
      {
        "id": 7,
        "name": "Pneumonia",
        "auroc": 0.7123893805309736,
        "status": "measured",
        "positive_count": 8,
        "negative_count": 226
      },
      {
        "id": 8,
        "name": "Atelectasis",
        "auroc": 0.7883116883116883,
        "status": "measured",
        "positive_count": 80,
        "negative_count": 154
      },
      {
        "id": 9,
        "name": "Pneumothorax",
        "auroc": 0.8064159292035398,
        "status": "measured",
        "positive_count": 8,
        "negative_count": 226
      },
      {
        "id": 10,
        "name": "Pleural Effusion",
        "auroc": 0.9246581463937796,
        "status": "measured",
        "positive_count": 67,
        "negative_count": 167
      },
      {
        "id": 11,
        "name": "Pleural Other",
        "auroc": 0.8583690987124464,
        "status": "measured",
        "positive_count": 1,
        "negative_count": 233
      },
      {
        "id": 12,
        "name": "Fracture",
        "auroc": null,
        "status": "unavailable_single_gt_class",
        "positive_count": 0,
        "negative_count": 234
      },
      {
        "id": 13,
        "name": "Support Devices",
        "auroc": 0.8579733608065347,
        "status": "measured",
        "positive_count": 107,
        "negative_count": 127
      }
    ],
    "scope": "14-label AUROC, not official five-pathology mean; debug subset does not establish full-test accuracy",
    "inference_executed": false
  }
}
```

The one-image AUROC check only validates the pipeline: it cannot yield a two-class ROC curve. The full split determines the available AUROC labels.
