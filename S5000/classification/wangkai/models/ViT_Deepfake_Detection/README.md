# Wvolf/ViT_Deepfake_Detection on S5000

Source: https://huggingface.co/Wvolf/ViT_Deepfake_Detection
Pinned revision f7f34ca885b39dfa712057fa3cc34c9372003003. Original config.json, preprocessor_config.json and pytorch_model.bin are in weights/. Upstream metadata: weights/source.json; pinned sizes/hashes: inference/download_weights.py and weights/SHA256SUMS. Checkpoint SHA-256: 7a653ae69f0c39545941da9b7d6ea309aa81c7d69946cdf06f4ea10b6a24eb0d. All files are checked before loading. PyTorch uses weights_only=True and strict loading-info validation; no remote custom code or classifier replacement.

## Data and preprocessing
Default shared input: dataset/140k-real-and-fake-faces/data, two test Parquet shards with 20000 images (10000 real, 10000 fake). Source label order real=0/fake=1 maps by name to native model labels Real=0/Fake=1. All source rows and generator annotations are checked; generator metadata Real/StyleGAN agrees with labels. Shard hashes and scope are recorded. Embedded image bytes are streamed without extraction or changing shared data.
Native AutoImageProcessor uses RGB -> bilinear resize 224x224 -> rescale 1/255 -> mean/std [0.5,0.5,0.5]. The original ViT has TWO output logits; softmax and argmax are used, not a single-logit sigmoid. Native eager attention is requested. No image augmentation is added.
This dataset tests real versus StyleGAN-generated faces. It does not establish performance on every face manipulation or deepfake method. Training overlap is unknown. Do not compare directly to the model-card accuracy without confirming the same data/protocol.

## Environment and execution
Existing /home/ecs-user/.venvs/wk-musa-s5000, no added packages. Dependencies maintained in ../../environment/wk-musa-s5000.txt and mapped in ../../environment/model_environment.csv. Actual versions in result/preparation/environment.json. Dataset/result paths resolve from inference.py, so launching from the project root works too.

```bash
source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MUSA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "/home/ecs-user/model inference for GPU adaptation/classification/wk/models/ViT_Deepfake_Detection"
python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2 --limit 32 && python inference.py --device musa:0 --precision float32 --batch-size 16 --num-workers 4 --warmup-batches 2
```
Select one idle physical GPU; 5 is an example, exposed as musa:0. Exactly one visible MUSA GPU is enforced. A short --limit run may contain just one ground-truth class; ROC-AUC is then null with an explicit undefined status. Full balanced data supports ROC-AUC.

## Outputs
inference.py launches the complete model/data/formatting/public evaluation pipeline. Unique result/smoke_* and result/face_test_* directories include predictions.jsonl, dataset_manifest.json, standardized_classification/{annotations,predictions,protocol,metrics}.json, binary_metrics.json, summary.json, evaluation_summary.json, run_record.json, run.log and status.json. Public classification/evaluate.py is invoked automatically. Supplementary binary metrics include FAKE-positive ROC-AUC, average precision, per-class reports and confusion matrix. Top-5 is not applicable to 2 classes. Forward time synchronizes MUSA and excludes warmup; loop time includes loading, warmup and output writes. Peak allocated GiB and throughput are recorded.
CPU preparation checks under result/preparation are not GPU experiment results. Formal GPU execution is left for the user.
