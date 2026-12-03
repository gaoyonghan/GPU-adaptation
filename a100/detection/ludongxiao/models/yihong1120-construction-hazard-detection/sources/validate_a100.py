"""Validate unchanged CPU and CUDA YOLO26x outputs on real COCO image inputs."""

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
import torchvision
from adapter import load
from coco_output import read_json, sha256, write_json


def main():
    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = Path(os.environ["COCO2017_ROOT"]).resolve(strict=True)
    annotation = dataset / "annotations/instances_val2017.json"
    coco = read_json(annotation)
    images = {row["id"]: row for row in coco["images"]}
    ordered = sorted(images)
    sample_ids = list(dict.fromkeys([ordered[0], 39769, ordered[len(ordered) // 2]]))
    result = ROOT / "result"
    result.mkdir(exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix=".validation-", dir=result) as temporary:
        folder = Path(temporary)
        cpu_stage, gpu_stage = folder / "cpu", folder / "cuda"
        cpu_stage.mkdir(); gpu_stage.mkdir()
        cpu, classes, prepare, _ = load(ROOT, torch.device("cpu"), coco["categories"], cpu_stage)
        gpu, gpu_classes, _, decode = load(ROOT, torch.device("cuda:0"), coco["categories"], gpu_stage)
        assert classes == gpu_classes == {1: "person"}
        with torch.inference_mode():
            for image_id in sample_ids:
                image = images[image_id]
                path = dataset / "val2017" / image["file_name"]
                tensor, shape = prepare(path)
                reference = cpu(tensor)
                candidate = gpu(tensor.to("cuda:0"))
                torch.cuda.synchronize()
                # Compare identical dense anchor indices before top300 sorting.
                expected = cpu.model[-1]._inference(reference[1]["one2one"]).cpu()
                actual = gpu.model[-1]._inference(candidate[1]["one2one"]).cpu()
                torch.cuda.synchronize()
                assert expected.shape == actual.shape == (1, 15, 8400)
                torch.testing.assert_close(actual[:, :4], expected[:, :4], atol=0.05, rtol=1e-4)
                torch.testing.assert_close(actual[:, 4:], expected[:, 4:], atol=1e-4, rtol=1e-3)
                detections = list(decode(candidate, shape, image))
                assert len(detections) <= 300 and all(category == 1 for category, _, _ in detections)
                cases.append(dict(
                    image_id=image_id, file_name=image["file_name"], image_sha256=sha256(path),
                    input_shape=list(tensor.shape), dense_output_shape=list(actual.shape),
                    final_output_shape=list(candidate[0].shape),
                    bbox_max_absolute_difference=float((actual[:, :4] - expected[:, :4]).abs().max()),
                    score_max_absolute_difference=float((actual[:, 4:] - expected[:, 4:]).abs().max()),
                    person_predictions=len(detections),
                ))
                print(cases[-1], flush=True)
        write_json(result / "runtime_validation_a100.json", dict(
            status="passed", model="yihong1120/Construction-Hazard-Detection",
            torch=torch.__version__, torchvision=torchvision.__version__,
            physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), device_name=torch.cuda.get_device_name(0),
            protocol="Original Ultralytics YOLO26x CPU FP32 versus CUDA FP32; dense one-to-one outputs before top300 sorting",
            tolerances=dict(bbox_atol=0.05, bbox_rtol=1e-4, score_atol=1e-4, score_rtol=1e-3),
            tf32=False, annotations_sha256=sha256(annotation), cases=cases,
            model_info=read_json(gpu_stage / "model_info.json"),
        ))
    print("Runtime comparison passed.", flush=True)


if __name__ == "__main__":
    main()
