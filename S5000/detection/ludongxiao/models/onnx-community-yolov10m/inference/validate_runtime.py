"""Compare the publisher's FP32 ONNX output with its CPU/MUSA graph adapter."""

import os
from pathlib import Path
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
from runner import python_environment

if os.environ.get("DETECTION_ENV_READY") != str(ROOT):
    python_environment(ROOT, ROOT.parents[3])

import numpy as np
import onnx
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment
import scipy
import torch
import torch_musa

from adapter import load
from coco_output import read_json, sha256, write_json

MODEL = "onnx-community/yolov10m"
SAMPLE_IDS = [139, 39769, 289594]
BOX_ATOL, BOX_RTOL = 0.05, 1e-4
SCORE_ATOL, SCORE_RTOL = 1e-4, 1e-3
MATCHING = (
    "All 300 rows; exact class-ID constraint with equal per-class counts; "
    "Hungarian matching separately within each class, minimizing "
    "sum(abs(candidate_xyxy-reference_xyxy))/640 + abs(candidate_score-reference_score). "
    "No confidence filtering, omitted rows, cross-class matches or relaxed tolerances."
)


def validate_output(value, label):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor")
    if value.device.type != "cpu" or value.dtype != torch.float32:
        raise ValueError(f"{label} must be a CPU float32 tensor")
    if tuple(value.shape) != (1, 300, 6):
        raise ValueError(f"{label} has unexpected shape: {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{label} contains non-finite values")
    rows = value[0]
    scores, labels = rows[:, 4], rows[:, 5]
    if not bool(((scores >= 0) & (scores <= 1)).all()):
        raise ValueError(f"{label} has scores outside [0,1]")
    if not bool(((labels == labels.round()) & (labels >= 0) & (labels < 80)).all()):
        raise ValueError(f"{label} has non-integer or invalid COCO80 label indices")
    return rows


def compare_outputs(reference, candidate, details):
    """Align end-to-end TopK detections while making category mismatch a hard failure."""
    reference = validate_output(reference, "ORT reference")
    candidate = validate_output(candidate, details["candidate"])
    reference_labels = reference[:, 5].to(torch.int64).numpy()
    candidate_labels = candidate[:, 5].to(torch.int64).numpy()
    reference_counts = np.bincount(reference_labels, minlength=80)
    candidate_counts = np.bincount(candidate_labels, minlength=80)
    details.update(
        reference_class_counts=reference_counts.tolist(),
        candidate_class_counts=candidate_counts.tolist(),
        rows=300,
    )
    if not np.array_equal(reference_counts, candidate_counts):
        details.update(status="failed", class_count_mismatches=[
            dict(label_index=int(index), reference=int(reference_counts[index]),
                 candidate=int(candidate_counts[index]))
            for index in np.flatnonzero(reference_counts != candidate_counts)
        ])
        raise AssertionError(f"{details['candidate']}: TopK class counts differ; every row must match its class")
    permutation = np.empty(300, dtype=np.int64)
    costs = []
    ref_array, cand_array = reference.numpy().astype(np.float64), candidate.numpy().astype(np.float64)
    for label_index in np.flatnonzero(reference_counts):
        ref_indices = np.flatnonzero(reference_labels == label_index)
        cand_indices = np.flatnonzero(candidate_labels == label_index)
        ref_rows, cand_rows = ref_array[ref_indices], cand_array[cand_indices]
        cost = (np.abs(ref_rows[:, None, :4] - cand_rows[None, :, :4]).sum(axis=2) / 640
                + np.abs(ref_rows[:, None, 4] - cand_rows[None, :, 4]))
        row_indices, column_indices = linear_sum_assignment(cost)
        permutation[ref_indices[row_indices]] = cand_indices[column_indices]
        costs.extend(cost[row_indices, column_indices].tolist())
    aligned = candidate[torch.from_numpy(permutation)]
    if len(np.unique(permutation)) != 300 or not torch.equal(aligned[:, 5], reference[:, 5]):
        raise AssertionError("Hungarian matching did not produce a complete same-class permutation")
    box_error = (aligned[:, :4] - reference[:, :4]).abs()
    score_error = (aligned[:, 4] - reference[:, 4]).abs()
    details.update(
        matched_candidate_indices=permutation.tolist(),
        all_classes_equal=True,
        boxes_max_absolute_difference_pixels=float(box_error.max()),
        scores_max_absolute_difference=float(score_error.max()),
        mean_matching_cost=float(np.mean(costs)),
    )
    try:
        torch.testing.assert_close(aligned[:, :4], reference[:, :4], atol=BOX_ATOL, rtol=BOX_RTOL)
        torch.testing.assert_close(aligned[:, 4], reference[:, 4], atol=SCORE_ATOL, rtol=SCORE_RTOL)
    except AssertionError as error:
        worst = torch.argsort(box_error.max(dim=1).values, descending=True)[:5].tolist()
        details.update(status="failed", error=str(error), worst_box_rows=[
            dict(reference_index=index, candidate_index=int(permutation[index]),
                 reference=reference[index].tolist(), candidate=aligned[index].tolist())
            for index in worst
        ])
        raise
    details["status"] = "passed"


def validate_decoded(decode, raw, transform, image, classes):
    detections = list(decode(raw, transform, image))
    if len(detections) > 300:
        raise AssertionError("Decoded detections exceed the original 300-row output")
    for category, corners, score in detections:
        if category not in classes or len(corners) != 4:
            raise AssertionError("Decoded output has an invalid COCO category or box")
        if not all(np.isfinite(float(value)) for value in (*corners, score)):
            raise AssertionError("Decoded output contains non-finite values")
        if not 0 <= float(score) <= 1:
            raise AssertionError("Decoded output has an invalid confidence")
    return len(detections)


def main():
    result = ROOT / "result"
    result.mkdir(exist_ok=True)
    annotation = ROOT.parents[3] / "dataset/coco2017/annotations/instances_val2017.json"
    weight_path = ROOT / "weights/model.onnx"
    report = dict(
        status="running", model=MODEL,
        protocol="Original FP32 ONNX Runtime CPU versus original-graph PyTorch CPU and MUSA FP32",
        matching_method=MATCHING,
        tolerances=dict(boxes_atol_pixels=BOX_ATOL, boxes_rtol=BOX_RTOL,
                        scores_atol=SCORE_ATOL, scores_rtol=SCORE_RTOL),
        torch=torch.__version__, torch_musa=torch_musa.__version__,
        onnx=onnx.__version__, onnxruntime=ort.__version__, scipy=scipy.__version__, numpy=np.__version__,
        physical_gpu=os.environ.get("MUSA_VISIBLE_DEVICES"), tf32=False,
        cases=[],
    )
    last_outputs = {}
    try:
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        torch.backends.mudnn.allow_tf32 = False
        torch.backends.musa.matmul.allow_tf32 = False
        report["device_name"] = torch.musa.get_device_name(0)
        report["annotations_sha256"] = sha256(annotation)
        report["weight_sha256"] = sha256(weight_path)
        coco = read_json(annotation)
        images = {row["id"]: row for row in coco["images"]}
        if not all(image_id in images for image_id in SAMPLE_IDS):
            raise ValueError("The three real-image validation cases are missing")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(weight_path), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError(f"Unexpected ORT providers: {session.get_providers()}")
        if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
            raise ValueError("Original ONNX graph must have one image input and one detection output")
        input_info = session.get_inputs()[0]
        if input_info.type != "tensor(float)":
            raise ValueError(f"Original ONNX input is not FP32: {input_info.type}")
        report.update(ort_providers=session.get_providers(), ort_input_name=input_info.name,
                      ort_output_name=session.get_outputs()[0].name)
        with tempfile.TemporaryDirectory(prefix=".validation-", dir=result) as temporary:
            folder = Path(temporary)
            cpu_stage, gpu_stage = folder / "cpu", folder / "musa"
            cpu_stage.mkdir()
            gpu_stage.mkdir()
            cpu, classes, prepare, cpu_decode = load(ROOT, torch.device("cpu"), coco["categories"], cpu_stage)
            gpu, gpu_classes, _, gpu_decode = load(ROOT, torch.device("musa:0"), coco["categories"], gpu_stage)
            if classes != gpu_classes or len(classes) != 80:
                raise ValueError("CPU/MUSA adapters must preserve the complete COCO80 mapping")
            report["cpu_model_info"] = read_json(cpu_stage / "model_info.json")
            report["model_info"] = read_json(gpu_stage / "model_info.json")
            with torch.inference_mode():
                for image_id in SAMPLE_IDS:
                    last_outputs = {}
                    image = images[image_id]
                    path = annotation.parents[1] / "val2017" / image["file_name"]
                    case = dict(image_id=image_id, file_name=image["file_name"], image_sha256=sha256(path))
                    report["cases"].append(case)
                    tensor, transform = prepare(path)
                    if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
                        raise ValueError("All backends must receive the same prepared CPU FP32 image")
                    if tuple(tensor.shape) != (1, 3, 640, 640):
                        raise ValueError(f"Unexpected prepared input shape: {tuple(tensor.shape)}")
                    case["input_shape"] = list(tensor.shape)
                    reference_array = session.run(None, {input_info.name: tensor.numpy()})[0]
                    last_outputs["onnxruntime_cpu"] = reference_array
                    reference = torch.from_numpy(reference_array)
                    validate_output(reference, "ORT CPU")
                    actual_cpu = cpu(tensor).detach().cpu()
                    last_outputs["torch_cpu"] = actual_cpu.numpy()
                    actual_gpu = gpu(tensor.to("musa:0"))
                    torch.musa.synchronize()
                    actual_gpu = actual_gpu.detach().cpu()
                    last_outputs["musa_fp32"] = actual_gpu.numpy()
                    case["output_shape"] = list(reference.shape)
                    case["comparisons"] = []
                    for name, actual in (("PyTorch CPU FP32", actual_cpu), ("MUSA FP32", actual_gpu)):
                        comparison = dict(candidate=name, reference="ONNX Runtime CPU FP32")
                        case["comparisons"].append(comparison)
                        compare_outputs(reference, actual, comparison)
                    case["decoded_predictions"] = dict(
                        onnxruntime_cpu=validate_decoded(cpu_decode, reference, transform, image, classes),
                        torch_cpu=validate_decoded(cpu_decode, actual_cpu, transform, image, classes),
                        musa=validate_decoded(gpu_decode, actual_gpu, transform, image, classes),
                    )
                    case["status"] = "passed"
                    print(case, flush=True)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc())
        if report["cases"]:
            report["cases"][-1]["status"] = "failed"
        if last_outputs:
            failure_path = result / "runtime_validation_failure.npz"
            np.savez_compressed(failure_path, **last_outputs)
            report["failure_output_artifact"] = dict(file=failure_path.name, sha256=sha256(failure_path))
        write_json(result / "runtime_validation.json", report)
        raise
    write_json(result / "runtime_validation.json", report)
    print("Original ONNX / PyTorch CPU / MUSA runtime comparisons passed.", flush=True)


if __name__ == "__main__":
    main()
