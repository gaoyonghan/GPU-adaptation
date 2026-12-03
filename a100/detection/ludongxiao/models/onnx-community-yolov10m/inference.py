"""CUDA entry point using the unchanged original graph and inference loop."""
import os
from pathlib import Path
import sys

os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'] = '0'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
ROOT = Path(__file__).resolve().parent
os.environ['DETECTION_ENV_READY'] = str(ROOT)
sys.path.insert(0, str(ROOT / 'inference'))
import runner
import adapter
from coco_output import write_json as original_write_json


def write_cuda_metadata(path, value):
    # Correct only the legacy S5000 backend descriptions, not model computation.
    if path.name == 'run.json':
        value = dict(value, timing=dict(value['timing']))
        value['timing']['scope'] = value['timing']['scope'].replace('PyTorch/MUSA', 'PyTorch/CUDA')
    elif path.name == 'model_info.json':
        value = dict(value)
        value['execution_backend'] = (
            'Original ONNX nodes/initializers executed with PyTorch/CUDA on A100; '
            'not ONNX Runtime CUDA EP; unchanged stable_argsort ONNX TopK tie rule'
        )
    original_write_json(path, value)


runner.write_json = write_cuda_metadata
adapter.write_json = write_cuda_metadata
if __name__ == '__main__':
    os.environ["DETECTION_ENV_READY"] = str(ROOT)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    dataset_root = Path(os.environ.get("A100_DATASET_ROOT", ROOT.parents[3] / "dataset"))
    options = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
    if "--device" not in options:
        sys.argv.extend(("--device", "cuda:0"))
    if "--dataset" not in options:
        sys.argv.extend(("--dataset", str(os.environ.get("COCO2017_ROOT", dataset_root / "coco2017"))))
    runner.run(ROOT, 'onnx-community/yolov10m', adapter.load)
