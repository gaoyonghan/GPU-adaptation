# BEiT large semantic segmentation on ADE20K

Model https://huggingface.co/microsoft/beit-large-finetuned-ade-640-640
Pinned revision a38fe98baf3d5a6f69fa1a07a62b698780e5dcb1.
Original safetensors and configuration verified by inference/download_weights.py.
Uses shared ../../environment/wk-musa-s5000.txt and /home/ecs-user/.venvs/wk-musa-s5000.
No additional dependencies.

    source /home/ecs-user/.venvs/wk-musa-s5000/bin/activate
    export MUSA_HOME=/usr/local/musa
    export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$MUSA_HOME/lib:$MUSA_HOME/lib64"
    export MUSA_VISIBLE_DEVICES=5
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    cd "/home/ecs-user/model inference for GPU adaptation"
    python -I -u classification/wk/models/beit-large-finetuned-ade-640-640/inference.py

Exactly one GPU, logical musa:0, FP32, eager attention, TF32 disabled.
Default evaluates 2000 ADE20K validation pairs. --limit 2 runs a smoke test.
Source dataset dataset/ADE20K/images/validation and annotations/validation.
Original ADE20K ground truth label 0 ignored; labels 1..150 mapped to model IDs 0..149.
Image processor uses original model config. Logits resized to original size before argmax.
Writes model-ID masks, per-class IoU, mean IoU, pixel accuracy, confusion matrix, logs and status to result/.
The segmentation scores are model-local, not yet adapted to segmentation/evaluate.py.
Paths in code derive from __file__. Full evaluation is started by the user.
