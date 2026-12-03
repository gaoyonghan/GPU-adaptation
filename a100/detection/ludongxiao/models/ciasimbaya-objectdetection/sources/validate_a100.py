"""Compare original DETR CPU and CUDA FP32 outputs on real COCO images."""

import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
from runner import python_environment

if os.environ.get("DETECTION_ENV_READY") != str(ROOT):
    python_environment(ROOT, ROOT.parents[3])

import torch
from adapter import load
from coco_output import read_json, sha256, write_json


def main():
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('A working A100 CUDA device is required')
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = Path(os.environ.get('COCO2017_ROOT', str(ROOT.parents[3] / 'dataset/coco2017')))
    annotation = dataset / "annotations/instances_val2017.json"
    coco = read_json(annotation)
    images = {row["id"]: row for row in coco["images"]}
    sample_ids = [139, 39769, 289594]
    if not all(image_id in images for image_id in sample_ids):
        raise ValueError("The real-image validation cases are missing from COCO2017 val2017")
    result = ROOT / "result"
    result.mkdir(exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix=".validation-", dir=result) as temporary:
        folder = Path(temporary)
        cpu_stage, gpu_stage = folder / "cpu", folder / "cuda"
        cpu_stage.mkdir()
        gpu_stage.mkdir()
        cpu, classes, prepare, cpu_decode = load(
            ROOT, torch.device("cpu"), coco["categories"], cpu_stage
        )
        gpu, gpu_classes, _, gpu_decode = load(
            ROOT, torch.device("cuda:0"), coco["categories"], gpu_stage
        )
        assert classes == gpu_classes and len(classes) == 80
        with torch.inference_mode():
            for image_id in sample_ids:
                image = images[image_id]
                path = dataset / "val2017" / image["file_name"]
                tensor, shape = prepare(path)
                assert tensor.device.type == "cpu" and tensor.dtype == torch.float32
                reference = cpu(tensor)
                candidate = gpu(tensor.to("cuda:0"))
                torch.cuda.synchronize()
                actual_logits = candidate.logits.cpu()
                actual_boxes = candidate.pred_boxes.cpu()
                assert tuple(reference.logits.shape) == tuple(actual_logits.shape) == (1, 100, 92)
                assert tuple(reference.pred_boxes.shape) == tuple(actual_boxes.shape) == (1, 100, 4)
                assert all(torch.isfinite(value).all() for value in (
                    reference.logits, reference.pred_boxes, actual_logits, actual_boxes
                ))
                torch.testing.assert_close(
                    actual_logits, reference.logits, atol=1e-3, rtol=1e-3
                )
                torch.testing.assert_close(
                    actual_boxes, reference.pred_boxes, atol=1e-4, rtol=1e-3
                )
                reference_detections = list(cpu_decode(reference, shape, image))
                detections = list(gpu_decode(candidate, shape, image))
                for decoded in (reference_detections, detections):
                    assert 0 < len(decoded) <= 100
                    assert all(category in classes for category, _, _ in decoded)
                cases.append(dict(
                    image_id=image_id,
                    file_name=image["file_name"],
                    image_sha256=sha256(path),
                    input_shape=list(tensor.shape),
                    logits_shape=list(actual_logits.shape),
                    boxes_shape=list(actual_boxes.shape),
                    logits_max_absolute_difference=float(
                        (actual_logits - reference.logits).abs().max()
                    ),
                    normalized_boxes_max_absolute_difference=float(
                        (actual_boxes - reference.pred_boxes).abs().max()
                    ),
                    cpu_postprocessed_predictions=len(reference_detections),
                    postprocessed_predictions=len(detections),
                ))
                print(cases[-1], flush=True)
        write_json(result / "runtime_validation_a100.json", dict(
            status="passed",
            model="ciasimbaya/ObjectDetection",
            torch=torch.__version__,
            cuda=torch.version.cuda,
            physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
            device_name=torch.cuda.get_device_name(0),
            protocol="Original Transformers DETR CPU FP32 versus CUDA FP32 on identical real-image inputs",
            tolerances=dict(
                logits_atol=1e-3, logits_rtol=1e-3,
                boxes_atol=1e-4, boxes_rtol=1e-3,
            ),
            tf32=False,
            annotations_sha256=sha256(annotation),
            cases=cases,
            model_info=read_json(gpu_stage / "model_info.json"),
        ))
    print("Runtime comparison passed.", flush=True)


if __name__ == "__main__":
    main()
