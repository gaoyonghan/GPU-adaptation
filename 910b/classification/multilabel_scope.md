# Multi-label classification scoring

`evaluate_multilabel.py` supports binary label vectors, including
`zehong/models/codewithdark--vit-chest-xray` on the complete CheXpert validation
split (234 images, five labels). It does not run a model or load images.

The model preserves the upstream label order: Cardiomegaly, Edema,
Consolidation, Pneumonia, No Finding. Predictions use sigmoid(logits) > 0.5;
softmax/argmax and single-label Top-1 are not appropriate.

From the model directory:

```bash
python ../../../evaluate_multilabel.py --run-dir "$PWD/result/full"
# Or score a standalone package:
python ../../../evaluate_multilabel.py --bundle "$PWD/result/full/scoring_bundle"
```

The run contains `inference_output.json` and a `scoring_bundle/` containing
`annotations.json`, `predictions.json`, and `protocol.json` (schema `multilabel-v1`).
The scorer requires matching unique sample IDs, ordered labels, and binary [N,L]
GT and predictions. Dataset conversion belongs to inference: this model maps
empty GT to zero and rejects uncertain (-1) values. The scorer does not silently
change GT values.

Outputs: `scoring_bundle/metrics.json` and, with --run-dir,
`evaluation_summary.json`. NumPy is the only third-party scoring dependency.
All metric values are fractions in [0,1].

- label_accuracy: correct binary label decisions / (images * labels).
- subset_accuracy: fraction of images with every label correct.
- micro_f1: compute F1 after summing TP/FP/FN across labels.
- macro_f1: mean of label-wise F1; zero denominators yield zero.

A one-image result checks the pipeline, not overall accuracy. An absent positive
label may yield F1 zero despite correct all-negative predictions. These metrics
must not be presented as single-label Top-1 or as AUROC.
