[中文](README.md) | [English](README.en.md)

# itsomk/chexpert-densenet121

## Existing local environment

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /data/lijianxu/env/shared/npu-m07-classification
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## Model and assets

Upstream: https://huggingface.co/itsomk/chexpert-densenet121. This project runs offline accelerator inference and exports predictions for a separate CPU scorer.

Prepare the files listed in [assets.json](assets.json) under `weights/`. Place the complete CheXpert-v1.0-small validation split (234 images) under `../../../../dataset/chexpert/`: `valid.csv` and its `valid/<patient>/<study>/<image>.jpg` files. Remove the leading `CheXpert-v1.0-small/` only when resolving CSV image paths; keep the original CSV. Obtain data separately under its access terms; the dataset and weights are not shipped with the code.

## Create and activate an environment

Ascend 910B, CANN 8.5.0, PyTorch 2.6.0+cpu and torch-npu 2.6.0.post5. Install the matching Ascend driver and CANN before using pip. Run from this model directory. The standalone requirements are taken from the existing shared environment; using it successfully is not proof of a clean installation on another host.

```bash
conda create -n chexpert-runtime python=3.10.22 pip -y
conda activate chexpert-runtime
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install -r requirements.txt
python -m pip check
```

For offline installation, download wheels on an identical Python/platform host with `python -m pip download --only-binary=:all: -d wheelhouse -r requirements.txt`, then use `python -m pip install --no-index --find-links wheelhouse -r requirements.txt`.

## Inference

```bash
python -B inference.py --weights weights --dataset-root ../../../../dataset/chexpert --output-root result/full
```

Relative asset and output paths resolve against this model directory, even when launched elsewhere. An existing output directory is never overwritten. Choose `result/run_002` for another run. Defaults: FP32, batch size 64, workers 8, three warmup forwards, no CPU fallback. Add `--max-samples 1 --output-root result/check_001` **instead of** the full output argument for a functional check. Device events measure forward only, excluding preprocessing, transfer, warmup, sigmoid and scoring.

## Offline scoring

Use **evaluate_chexpert_auroc.py**, not the single-label `evaluate.py`. From this model directory:

```bash
python -B ../../../evaluate_chexpert_auroc.py --run-dir "$PWD/result/full"
```

The scorer reads only `inference_output.json` and `scoring_bundle/{annotations,predictions,protocol}.json`; it does not load a model or images. Outputs are `evaluation_summary.json` and `scoring_bundle/metrics.json`. Keep the whole run directory together.

The 14 output columns follow the upstream model card. Use RGB, bilinear resize to 224×224, ToTensor and ImageNet mean/std; load every checkpoint key strictly. Empty and uncertain (-1) GT become zero (U-Zeros). AUROC uses sigmoid probabilities without thresholding. A label needs positive and negative GT; otherwise AUROC is null and excluded from `mean_auroc_over_available_labels`. In the 234-image validation split, Fracture has no positives: report the mean over 13 available labels. This is not the official five-pathology mean or a claim to reproduce the model-card score on another split.
