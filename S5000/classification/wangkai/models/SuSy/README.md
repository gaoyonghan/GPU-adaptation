# SuSy on S5000, Synthbuster synthetic-only detection

Original model: https://huggingface.co/HPAI-BSC/SuSy
Pinned revision: 78b4dabc543efb84384aa5605f93063c2d1b45fe
Original SuSy.pt TorchScript weights in weights/, SHA256 fa10fae300ee2742c7a373b6c3332c2595b461954b8f5616d2d382ef2751020e.
No model rewrite, retraining, head replacement or model-forward CPU fallback.
Original test_image.py, test_patch.py and README are preserved in inference/upstream/.

## Environment and one-GPU run

Uses the contributor shared wk-musa-s5000 environment and ../../environment/wk-musa-s5000.txt.
Added scikit-image==0.25.2, ImageIO==2.38.0, lazy-loader==0.6, tifffile==2025.5.10,
recorded in the flat shared dependency list and cached in the shared wheelhouse.
Environment creation instructions are in ../../environment/README.md.

    source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
    export MUSA_HOME=/usr/local/musa
    export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
    export MUSA_VISIBLE_DEVICES=5
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    cd "/home/ecs-user/model inference for GPU adaptation"
    python -I -u classification/wk/models/SuSy/inference.py --batch-size 5

Choose an available physical card. Exactly one GPU must be visible, addressed as logical musa:0.
FP32 and TF32 disabled. --batch-size controls patches per GPU forward, not number of images.
Each image is processed separately, with at most five selected patches.
Default runs all 9000 images. --limit 9 is a small smoke run covering all nine source generators.
The first image is also evaluated on CPU to check original TorchScript CPU/MUSA numerical consistency;
this validation is excluded from forward timing. All subsequent model forwards run on MUSA.
Code paths derive from __file__, with no dependency on another model directory.

## Dataset and interpretation

Uses only dataset/synthbuster_eval/synthbuster.zip. No RAISE or other real images are added.
The archive contains 9000 synthetic images, nine generators with 1000 images each.
A pinned SHA256, file size, image list and group counts are in inference/dataset_snapshot.json.
Every invocation verifies the whole archive before inference. ZIP images are read directly, not extracted.
Ground truth is synthetic=1 for every source image, independent of model predictions.
Native model classes are authentic, dalle-3-images, diffusiondb, midjourney-images, midjourney_tti, realisticSDXL.
Source generator labels are retained for subgroup detection recall, not fabricated as six-way attribution targets.
The source classes do not match all six native model classes.

Primary metric is synthetic recall (detected synthetic / all synthetic images), overall and by source generator.
There are no authentic images: false-positive rate, specificity and ROC-AUC are unavailable and recorded null.
The public classification scorer also produces generic single-label metrics, but those cannot be interpreted
as complete binary performance. On this single-positive dataset, accuracy equals synthetic recall.
Do not present these results as complete real-vs-synthetic discrimination or model-card reproduction.

## Native preprocessing and explicit image aggregation

Native non-overlapping 224x224 patches are cut without resizing; incomplete right/bottom strips are ignored.
Loop order x then y, as upstream test_image.py.
Each patch is converted using torchvision PILToTensor and Grayscale (uint8), then
skimage graycomatrix(distance=5, angle=0, levels=256, symmetric=True, normed=True)
and graycoprops(property=contrast). Select np.argsort(scores)[::-1][:5].
Images yielding fewer than five complete patches use all available patches, as in upstream code.
An image smaller than one full patch fails rather than being silently resized.
Tensor conversion is RGB uint8 -> channel-first float32 /255, without further normalization.
Preprocessing exact tensor equality against upstream code is checked in result/preprocessing_validation.json.

The model already returns six probabilities: no second softmax is applied.
Upstream test_image.py prints per-patch outputs without defining an image-level aggregation.
This experiment explicitly averages six-class probabilities across selected patches,
sets p_synthetic=sum(mean probabilities of classes 1..5), and predicts synthetic when
p_synthetic>p_authentic (0.5 threshold; ties authentic).
All patch coordinates, contrast scores, native six-class probabilities and their mean are preserved.
This fixed policy is an experiment choice, not a claim about the paper's complete evaluation pipeline.

## Unified entry and outputs

inference.py downloads/verifies original weights, validates the archive, extracts/selects patches,
checks CPU/MUSA agreement, runs inference, aggregates, creates standard binary classification bundles
and invokes classification/evaluate.py. Native detection count must match public accuracy.
All output stays inside this model's result/, under synthbuster_*/ (or smoke_*/ with --limit):
predictions.jsonl, ground_truth_manifest.json, runtime_validation.json, summary.json,
run.log, run_record.json, status.json, inference_output.json, evaluation_summary.json,
and standardized_classification/{annotations,predictions,protocol,metrics}.json.
summary.json contains total and per-generator recall, timing, memory, precision, versions and limitations.
Forward timing synchronizes MUSA and excludes CPU/MUSA validation. Elapsed includes validation,
image decode, contrast ranking, data transfer and output; archive verification and scoring are excluded.
Full 9000-image inference is left for the user; preparation runs only small smoke checks.
