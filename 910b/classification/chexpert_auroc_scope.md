# CheXpert 14-label AUROC scoring

`evaluate_chexpert_auroc.py` supports
`zehong/models/itsomk--chexpert-densenet121`, preserving all 14 output labels in
the upstream order. It is separate from both single-label `evaluate.py` and the
five-label threshold-based `evaluate_multilabel.py`.

From the model directory:

```bash
python ../../../evaluate_chexpert_auroc.py --run-dir "$PWD/result/full"
# Or --bundle "$PWD/result/full/scoring_bundle"
```

The scorer uses NumPy and scikit-learn `roc_auc_score`; it loads no model or
images. It reads `inference_output.json` and a bundle containing `annotations.json`
(ordered 14-label binary GT), `predictions.json` (sigmoid probabilities), and
`protocol.json` (schema `chexpert-auroc-v1`, completion data and artifact hashes).
GT conversion is explicit in inference: empty GT and -1 become zero (U-Zeros).
The scorer itself only accepts binary GT and does not reorder or relabel it.

AUROC is computed only when a label has both positive and negative GT. Other
labels get null AUROC and `unavailable_single_gt_class`; the mean covers available
labels only. The complete 234-image valid split has no positive Fracture cases,
so the reported mean covers 13 labels. A one-image test cannot establish AUROC.

Outputs: `scoring_bundle/metrics.json` and `evaluation_summary.json` with
--run-dir. AUROC values use fractions in [0,1]. This is not the official
five-pathology competition mean or a claim to match the model-card result on an
unspecified validation split. Scoring does not measure forward latency.
