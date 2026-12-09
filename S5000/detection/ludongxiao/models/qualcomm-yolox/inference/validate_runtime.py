"""Compare the original Qualcomm FP32 ONNX with its CPU/MUSA graph adapter."""

import os
from pathlib import Path
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'inference'))
from runner import python_environment

if os.environ.get('DETECTION_ENV_READY') != str(ROOT):
    python_environment(ROOT, ROOT.parents[3])

import numpy as np
import onnx
import onnxruntime as ort
import scipy
from scipy.optimize import linear_sum_assignment
import torch
import torch_musa

from adapter import load
from coco_output import read_json, sha256, write_json

MODEL = 'qualcomm/Yolo-X'
SAMPLE_IDS = [139, 39769, 289594]
OUTPUT_NAMES = ['boxes', 'scores', 'class_idx']
RAW_BOX_ATOL, RAW_BOX_RTOL = 0.05, 1e-4
SCORE_ATOL, SCORE_RTOL = 1e-4, 1e-3
FINAL_BOX_ATOL, FINAL_BOX_RTOL = 0.1, 1e-4
ACTIVE_SCORE_THRESHOLD = 0.001
EXPECTED_SHAPES = dict(boxes=(1, 8400, 4), scores=(1, 8400), class_idx=(1, 8400))
MATCHING = (
    'Raw outputs preserve all 8400 anchor positions; boxes and scores are compared '
    'elementwise. Labels must agree at every anchor with either backend score >=0.001; '
    'label changes below both score thresholds are recorded separately. Native CPU '
    'class-aware NMS/coordinate decoding is then compared with equal counts per COCO '
    'class and Hungarian matching within each class, minimizing original-pixel box '
    'L1/max(image_height,image_width) + absolute score difference. No cross-class '
    'matches, omitted decoded detections or tolerance widening.'
)


def cpu_output(raw, label):
    if not isinstance(raw, dict) or set(raw) != set(OUTPUT_NAMES):
        raise TypeError(f'{label} must return boxes/scores/class_idx tensors')
    result = {}
    for name in OUTPUT_NAMES:
        value = raw[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'{label}/{name} must be a torch.Tensor')
        if tuple(value.shape) != EXPECTED_SHAPES[name]:
            raise ValueError(f'{label}/{name}: unexpected shape {tuple(value.shape)}')
        expected_dtype = torch.uint8 if name == 'class_idx' else torch.float32
        if value.dtype != expected_dtype:
            raise ValueError(f'{label}/{name}: expected {expected_dtype}, found {value.dtype}')
        result[name] = value.detach().cpu()
    if not torch.isfinite(result['boxes']).all() or not torch.isfinite(result['scores']).all():
        raise ValueError(f'{label} contains non-finite boxes or scores')
    if not ((result['scores'] >= 0) & (result['scores'] <= 1)).all():
        raise ValueError(f'{label} has scores outside [0,1]')
    if not (result['class_idx'] < 80).all():
        raise ValueError(f'{label} has a class index outside the native COCO80 dictionary')
    return result


def compare_raw(reference, candidate, details):
    box_error = (candidate['boxes'] - reference['boxes']).abs()
    score_error = (candidate['scores'] - reference['scores']).abs()
    active = ((reference['scores'] >= ACTIVE_SCORE_THRESHOLD)
              | (candidate['scores'] >= ACTIVE_SCORE_THRESHOLD))
    changed = candidate['class_idx'] != reference['class_idx']
    active_changes = changed & active
    inactive_changes = changed & ~active
    threshold_crossings = ((reference['scores'] >= ACTIVE_SCORE_THRESHOLD)
                          != (candidate['scores'] >= ACTIVE_SCORE_THRESHOLD))
    details.update(
        anchors=8400,
        boxes_max_absolute_difference_input_pixels=float(box_error.max()),
        scores_max_absolute_difference=float(score_error.max()),
        active_anchor_union=int(active.sum()),
        reference_active_anchors=int((reference['scores'] >= ACTIVE_SCORE_THRESHOLD).sum()),
        candidate_active_anchors=int((candidate['scores'] >= ACTIVE_SCORE_THRESHOLD).sum()),
        active_label_mismatches=int(active_changes.sum()),
        below_threshold_label_changes=int(inactive_changes.sum()),
        below_threshold_changed_anchor_indices=inactive_changes[0].nonzero().flatten().tolist(),
        active_threshold_crossings=int(threshold_crossings.sum()),
        threshold_crossing_anchor_indices=threshold_crossings[0].nonzero().flatten().tolist(),
    )
    if active_changes.any():
        indices = active_changes[0].nonzero().flatten().tolist()
        details['active_label_mismatch_rows'] = [dict(
            anchor_index=index,
            reference_class=int(reference['class_idx'][0, index]),
            candidate_class=int(candidate['class_idx'][0, index]),
            reference_score=float(reference['scores'][0, index]),
            candidate_score=float(candidate['scores'][0, index]),
        ) for index in indices]
        raise AssertionError(f"{details['candidate']}: active-anchor class indices differ")
    try:
        torch.testing.assert_close(candidate['boxes'], reference['boxes'],
                                   atol=RAW_BOX_ATOL, rtol=RAW_BOX_RTOL)
        torch.testing.assert_close(candidate['scores'], reference['scores'],
                                   atol=SCORE_ATOL, rtol=SCORE_RTOL)
    except AssertionError as error:
        worst_box = box_error[0].max(dim=-1).values.argsort(descending=True)[:5].tolist()
        worst_score = score_error[0].argsort(descending=True)[:5].tolist()
        details.update(status='failed', error=str(error), worst_box_rows=[dict(
            anchor_index=index, reference=reference['boxes'][0, index].tolist(),
            candidate=candidate['boxes'][0, index].tolist(),
        ) for index in worst_box], worst_score_rows=[dict(
            anchor_index=index, reference=float(reference['scores'][0, index]),
            candidate=float(candidate['scores'][0, index]),
        ) for index in worst_score])
        raise
    details['status'] = 'passed'


def decoded_rows(decode, raw, transform, image, classes, label):
    rows = list(decode(raw, transform, image))
    if len(rows) > 8400:
        raise AssertionError(f'{label}: decoded detections exceed the native anchor count')
    normalized = []
    for category, corners, score in rows:
        if int(category) != category or int(category) not in classes or len(corners) != 4:
            raise AssertionError(f'{label}: invalid COCO category or box')
        box = list(map(float, corners))
        confidence = float(score)
        if not all(np.isfinite(value) for value in (*box, confidence)):
            raise AssertionError(f'{label}: non-finite decoded detection')
        if not (box[2] > box[0] and box[3] > box[1]):
            raise AssertionError(f'{label}: decoded box has nonpositive area')
        if not ACTIVE_SCORE_THRESHOLD <= confidence <= 1:
            raise AssertionError(f'{label}: decoded score differs from the fixed AP threshold')
        normalized.append([*box, confidence, int(category)])
    return torch.tensor(normalized, dtype=torch.float64).reshape(-1, 6)


def compare_decoded(reference, candidate, image, classes, details):
    expected_labels = reference[:, 5].to(torch.int64).numpy()
    actual_labels = candidate[:, 5].to(torch.int64).numpy()
    category_ids = sorted(classes)
    expected_counts = {str(category): int((expected_labels == category).sum()) for category in category_ids}
    actual_counts = {str(category): int((actual_labels == category).sum()) for category in category_ids}
    details.update(reference_predictions=len(reference), candidate_predictions=len(candidate),
                   reference_class_counts=expected_counts, candidate_class_counts=actual_counts)
    if expected_counts != actual_counts:
        details.update(status='failed', class_count_mismatches=[dict(
            category_id=category, reference=expected_counts[str(category)],
            candidate=actual_counts[str(category)],
        ) for category in category_ids if expected_counts[str(category)] != actual_counts[str(category)]])
        raise AssertionError(f"{details['candidate']}: native NMS counts differ within a COCO class")
    if not len(reference):
        details.update(status='passed', matched_candidate_indices=[], all_classes_equal=True,
                       boxes_max_absolute_difference_original_pixels=0.0,
                       scores_max_absolute_difference=0.0, mean_matching_cost=0.0)
        return
    permutation = np.empty(len(reference), dtype=np.int64)
    costs = []
    ref_array, cand_array = reference.numpy(), candidate.numpy()
    scale = max(image['height'], image['width'])
    for category in category_ids:
        expected_indices = np.flatnonzero(expected_labels == category)
        if not len(expected_indices):
            continue
        actual_indices = np.flatnonzero(actual_labels == category)
        ref_rows, cand_rows = ref_array[expected_indices], cand_array[actual_indices]
        cost = (np.abs(ref_rows[:, None, :4] - cand_rows[None, :, :4]).sum(axis=2) / scale
                + np.abs(ref_rows[:, None, 4] - cand_rows[None, :, 4]))
        row_indices, column_indices = linear_sum_assignment(cost)
        permutation[expected_indices[row_indices]] = actual_indices[column_indices]
        costs.extend(cost[row_indices, column_indices].tolist())
    aligned = candidate[torch.from_numpy(permutation)]
    if len(np.unique(permutation)) != len(reference) or not torch.equal(aligned[:, 5], reference[:, 5]):
        raise AssertionError('Native NMS matching is not a complete same-class permutation')
    box_error = (aligned[:, :4] - reference[:, :4]).abs()
    score_error = (aligned[:, 4] - reference[:, 4]).abs()
    details.update(matched_candidate_indices=permutation.tolist(), all_classes_equal=True,
                   boxes_max_absolute_difference_original_pixels=float(box_error.max()),
                   scores_max_absolute_difference=float(score_error.max()),
                   mean_matching_cost=float(np.mean(costs)))
    try:
        torch.testing.assert_close(aligned[:, :4], reference[:, :4],
                                   atol=FINAL_BOX_ATOL, rtol=FINAL_BOX_RTOL)
        torch.testing.assert_close(aligned[:, 4], reference[:, 4], atol=SCORE_ATOL, rtol=SCORE_RTOL)
    except AssertionError as error:
        worst = box_error.max(dim=1).values.argsort(descending=True)[:5].tolist()
        details.update(status='failed', error=str(error), worst_box_rows=[dict(
            reference_index=index, candidate_index=int(permutation[index]),
            reference=reference[index].tolist(), candidate=aligned[index].tolist(),
        ) for index in worst])
        raise
    details['status'] = 'passed'


def main():
    result = ROOT / 'result'
    result.mkdir(exist_ok=True)
    annotation = ROOT.parents[3] / 'dataset/coco2017/annotations/instances_val2017.json'
    graph_dir = ROOT / 'weights/yolox-onnx-float/yolox_onnx'
    weight_path = graph_dir / 'yolox.onnx'
    report = dict(
        status='running', model=MODEL,
        protocol='Original Qualcomm FP32 ONNX Runtime CPU versus original-graph PyTorch CPU and MUSA on three identical real-image inputs; not full5000 CPU/AP parity',
        matching_method=MATCHING,
        tolerances=dict(raw_boxes_atol_input_pixels=RAW_BOX_ATOL, raw_boxes_rtol=RAW_BOX_RTOL,
                        scores_atol=SCORE_ATOL, scores_rtol=SCORE_RTOL,
                        final_boxes_atol_original_pixels=FINAL_BOX_ATOL, final_boxes_rtol=FINAL_BOX_RTOL),
        active_anchor_score_threshold=ACTIVE_SCORE_THRESHOLD,
        torch=torch.__version__, torch_musa=torch_musa.__version__, onnx=onnx.__version__,
        onnxruntime=ort.__version__, scipy=scipy.__version__, numpy=np.__version__,
        physical_gpu=os.environ.get('MUSA_VISIBLE_DEVICES'), tf32=False, cases=[],
    )
    last_outputs = {}
    try:
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision('highest')
        torch.backends.mudnn.allow_tf32 = False
        torch.backends.musa.matmul.allow_tf32 = False
        report['device_name'] = torch.musa.get_device_name(0)
        report['annotations_sha256'] = sha256(annotation)
        report['weight_files_sha256'] = {name: sha256(graph_dir / name) for name in ['yolox.onnx', 'yolox.data']}
        coco = read_json(annotation)
        images = {row['id']: row for row in coco['images']}
        if not all(image_id in images for image_id in SAMPLE_IDS):
            raise ValueError('The three fixed real-image cases are missing')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(weight_path), sess_options=options, providers=['CPUExecutionProvider'])
        if session.get_providers() != ['CPUExecutionProvider']:
            raise ValueError(f'Unexpected ORT providers: {session.get_providers()}')
        if len(session.get_inputs()) != 1 or set(output.name for output in session.get_outputs()) != set(OUTPUT_NAMES):
            raise ValueError('Original ONNX graph interface differs')
        info = session.get_inputs()[0]
        if info.name != 'image' or info.type != 'tensor(float)' or info.shape != [1, 3, 640, 640]:
            raise ValueError('Original ONNX image input differs')
        report.update(ort_providers=session.get_providers(), ort_input_name=info.name,
                      ort_output_names=OUTPUT_NAMES)
        with tempfile.TemporaryDirectory(prefix='.validation-', dir=result) as temporary:
            stage = Path(temporary)
            cpu_stage, gpu_stage = stage / 'cpu', stage / 'musa'
            cpu_stage.mkdir(); gpu_stage.mkdir()
            cpu, classes, prepare, cpu_decode = load(ROOT, torch.device('cpu'), coco['categories'], cpu_stage)
            gpu, gpu_classes, _, gpu_decode = load(ROOT, torch.device('musa:0'), coco['categories'], gpu_stage)
            if classes != gpu_classes or len(classes) != 80:
                raise ValueError('CPU/MUSA adapters must preserve complete official COCO80 labels')
            report['cpu_model_info'] = read_json(cpu_stage / 'model_info.json')
            report['model_info'] = read_json(gpu_stage / 'model_info.json')
            with torch.inference_mode():
                for image_id in SAMPLE_IDS:
                    last_outputs = {}
                    image = images[image_id]
                    path = annotation.parents[1] / 'val2017' / image['file_name']
                    case = dict(image_id=image_id, file_name=image['file_name'], image_sha256=sha256(path))
                    report['cases'].append(case)
                    tensor, transform = prepare(path)
                    if tensor.device.type != 'cpu' or tensor.dtype != torch.float32 or tuple(tensor.shape) != (1, 3, 640, 640):
                        raise ValueError('All backends must receive the same CPU FP32 [1,3,640,640] input')
                    case['input_shape'] = list(tensor.shape)
                    values = session.run(OUTPUT_NAMES, {info.name: tensor.numpy()})
                    reference = cpu_output({name: torch.from_numpy(value) for name, value in zip(OUTPUT_NAMES, values)}, 'ORT CPU')
                    for name, value in reference.items():
                        last_outputs['onnxruntime_cpu_' + name] = value.numpy()
                    actual_cpu = cpu_output(cpu(tensor), 'PyTorch CPU FP32')
                    for name, value in actual_cpu.items():
                        last_outputs['torch_cpu_' + name] = value.numpy()
                    native_gpu = gpu(tensor.to('musa:0'))
                    torch.musa.synchronize()
                    actual_gpu = cpu_output(native_gpu, 'MUSA FP32')
                    for name, value in actual_gpu.items():
                        last_outputs['musa_fp32_' + name] = value.numpy()
                    case['output_shapes'] = {name: list(value.shape) for name, value in reference.items()}
                    case['raw_comparisons'] = []
                    for label, actual in [('PyTorch CPU FP32', actual_cpu), ('MUSA FP32', actual_gpu)]:
                        details = dict(candidate=label, reference='ONNX Runtime CPU FP32')
                        case['raw_comparisons'].append(details)
                        compare_raw(reference, actual, details)
                    decoded_reference = decoded_rows(cpu_decode, reference, transform, image, classes, 'ORT CPU')
                    decoded_cpu = decoded_rows(cpu_decode, actual_cpu, transform, image, classes, 'PyTorch CPU FP32')
                    decoded_gpu = decoded_rows(gpu_decode, actual_gpu, transform, image, classes, 'MUSA FP32')
                    for label, value in [('onnxruntime_cpu', decoded_reference), ('torch_cpu', decoded_cpu), ('musa_fp32', decoded_gpu)]:
                        last_outputs[label + '_decoded'] = value.numpy()
                    case['decoded_predictions'] = dict(onnxruntime_cpu=len(decoded_reference), torch_cpu=len(decoded_cpu), musa=len(decoded_gpu))
                    case['final_comparisons'] = []
                    for label, actual in [('PyTorch CPU FP32', decoded_cpu), ('MUSA FP32', decoded_gpu)]:
                        details = dict(candidate=label, reference='ONNX Runtime CPU FP32')
                        case['final_comparisons'].append(details)
                        compare_decoded(decoded_reference, actual, image, classes, details)
                    case['status'] = 'passed'
                    print(case, flush=True)
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        if report['cases']:
            report['cases'][-1]['status'] = 'failed'
        if last_outputs:
            failure = result / 'runtime_validation_failure.npz'
            np.savez_compressed(failure, **last_outputs)
            report['failure_output_artifact'] = dict(file=failure.name, sha256=sha256(failure))
        write_json(result / 'runtime_validation.json', report)
        raise
    write_json(result / 'runtime_validation.json', report)
    print('Original Qualcomm ONNX / PyTorch CPU / MUSA raw and native-decoded comparisons passed.', flush=True)


if __name__ == '__main__':
    main()
