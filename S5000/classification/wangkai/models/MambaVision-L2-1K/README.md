# MambaVision-L2-1K on S5000

Model: https://huggingface.co/nvidia/MambaVision-L2-1K
Pinned revision: b6667624e1d7454247613993aff4c196faae258c.
Original config.json and model.safetensors are in weights/. SHA256SUMS records verified hashes.
Original model/configuration code and NVIDIA license are preserved in inference/upstream/.

## Environment and one-GPU run

Use the contributor's shared wk-musa-s5000 environment, recorded in ../../environment/wk-musa-s5000.txt.
New dependency for this model: einops==0.8.1. No CUDA mamba-ssm package is installed.

    source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
    export MUSA_HOME=/usr/local/musa
    export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
    export MUSA_VISIBLE_DEVICES=5
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    cd "/home/ecs-user/model inference for GPU adaptation"
    python -I -u classification/wk/models/MambaVision-L2-1K/inference.py --batch-size 8

Select an available physical card before running. The process requires exactly one visible GPU and uses logical musa:0.
Default run covers the complete 50,000-row ImageNet-1K validation manifest.
--limit 9 is a small smoke run, not a full benchmark. Default --num-workers 0.
Paths inside code derive from __file__. No dependence on other model directories.

## Dataset and preprocessing

Shared dataset: dataset/imagenet-1k/val and its parent hf_labels.csv, imagenet1k_synsets.txt.
Manifest source class_id is the ground truth; predictions never generate ground truth.
Input: RGB, timm evaluation transform 224x224, bicubic, crop_pct=1.0, crop_mode=center,
ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225], from original HF config.
The model-card sample accidentally passes crop_pct as crop_mode; this entry uses the actual config string center.
The original 1000-class head and all parameters are loaded strictly from safetensors.

## MUSA backend adaptation and limits

The pinned original source imports a CUDA-only selective_scan_fn. The loader changes only this import
in memory to inference/selective_scan_musa.py; original files remain intact.
TF32 matmul and convolution are disabled explicitly.
This inference-only FP32 real variable-B/C implementation composes affine recurrence pairs by parallel prefix,
preserving the selective state-space equation, all sequence positions and learned parameters.
Addition is reassociated, so small floating point differences from sequential/CUDA implementations are expected.
Unsupported complex or grouped-B/C inputs fail explicitly; this checkpoint uses real B,C of shape batch,state,length.
There is no CUDA extension, CPU fallback for model forward, retraining, classifier replacement or weight conversion.
Performance measures this PyTorch MUSA adaptation and is not the fused CUDA kernel performance.
inference/validate_scan.py compares CPU and MUSA outputs and final states with official mamba v2.2.4
selective_scan_ref, extracted without importing its CUDA extension.
The validation report is result/scan_validation.json.

## Unified flow and outputs

inference.py verifies weights, loads the pinned source with the backend adaptation, preprocesses images,
runs FP32 inference, writes original Top-5 predictions, converts them to the project classification bundle,
and calls classification/evaluate.py. Native and public Top-1/Top-5 counts must agree.
All run artifacts remain under this model's result/:
imagenet_val_*/ for full runs, smoke_*/ for limited runs, each with predictions.jsonl,
summary.json, run.log, status.json, run_record.json, inference_output.json,
evaluation_summary.json and standardized_classification/{annotations,predictions,protocol,metrics}.json.
Forward timing synchronizes MUSA and excludes warmup; elapsed timing includes warmup, image loading and output.
Full 50,000-image experiment is left to the user; preparation validates only a small subset.
