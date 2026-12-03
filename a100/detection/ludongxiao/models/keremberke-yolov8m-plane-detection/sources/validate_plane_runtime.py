"""Compare the published FP32 fused model on CPU and MUSA using real Overhead Plane Detector v4 valid images."""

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
import torch_musa

from adapter import load
from coco_output import read_json, sha256, write_json


def main():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    dataset = ROOT.parents[3] / "dataset/overhead-plane-detector-v4-valid"
    annotation = dataset / "annotations/instances.json"
    coco = read_json(annotation)
    positive_ids = sorted({row["image_id"] for row in coco["annotations"] if row["category_id"] == 0})
    image_map = {row["id"]: row for row in coco["images"]}
    sample_ids = list(dict.fromkeys([positive_ids[0], positive_ids[-1], min(set(image_map) - set(positive_ids))]))
    result_dir = ROOT / "result"
    result_dir.mkdir(exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix=".validate-", dir=result_dir) as temporary:
        folder = Path(temporary)
        cpu_stage, gpu_stage = folder / "cpu", folder / "musa"
        cpu_stage.mkdir()
        gpu_stage.mkdir()
        cpu, classes, prepare, decode = load(ROOT, torch.device("cpu"), coco["categories"], cpu_stage, original_dataset=True)
        gpu, gpu_classes, _, gpu_decode = load(ROOT, torch.device("musa:0"), coco["categories"], gpu_stage, original_dataset=True)
        assert classes == gpu_classes == {0: "planes"}
        with torch.inference_mode():
            for image_id in sample_ids:
                image = image_map[image_id]
                path = dataset / "images" / image["file_name"]
                tensor, shape = prepare(path)
                reference = cpu(tensor)
                candidate = gpu(tensor.to("musa:0"))
                torch.musa.synchronize()
                expected, actual = reference[0].cpu(), candidate[0].cpu()
                torch.testing.assert_close(actual[:, :4], expected[:, :4], atol=0.05, rtol=1e-4)
                torch.testing.assert_close(actual[:, 4:], expected[:, 4:], atol=1e-4, rtol=1e-3)
                detections = list(gpu_decode(candidate, shape, image))
                assert all(category == 0 for category, _, _ in detections)
                cases.append(dict(
                    image_id=image_id, file_name=image["file_name"], image_sha256=sha256(path),
                    input_shape=list(tensor.shape), output_shape=list(actual.shape),
                    bbox_max_absolute_difference=float((actual[:, :4] - expected[:, :4]).abs().max()),
                    score_max_absolute_difference=float((actual[:, 4:] - expected[:, 4:]).abs().max()),
                    musa_predictions_after_nms=len(detections),
                ))
                print(cases[-1], flush=True)
        record = dict(
            status="passed", model="keremberke/yolov8m-plane-detection",
            torch=torch.__version__, torch_musa=torch_musa.__version__,
            physical_device=os.environ.get("MUSA_VISIBLE_DEVICES"), device_name=torch.musa.get_device_name(0),
            protocol="Original Ultralytics 8.0.21 fused CPU FP32 versus MUSA FP32 on identical real-image inputs",
            tolerances=dict(bbox_atol=0.05, bbox_rtol=1e-4, score_atol=1e-4, score_rtol=1e-3),
            tf32=False, annotations_sha256=sha256(annotation), cases=cases,
            model_info=read_json(gpu_stage / "model_info.json"),
        )
        write_json(result_dir / "runtime_validation_original.json", record)
    print("Runtime comparison passed.", flush=True)


if __name__ == "__main__":
    main()
