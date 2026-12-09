"""Compare the original CourtSide FP32 fused model on three real COCO inputs."""
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'inference'))
from runner import python_environment
if os.environ.get('DETECTION_ENV_READY') != str(ROOT):
    python_environment(ROOT, ROOT.parents[3])

import torch
import torch_musa
from adapter import load
from coco_output import read_json, sha256, write_json


def main():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    dataset = ROOT.parents[3] / 'dataset/coco2017'
    annotation = dataset / 'annotations/instances_val2017.json'
    coco = read_json(annotation)
    image_map = {row['id']: row for row in coco['images']}
    sample_ids = [139, 872, 885]
    if not all(image_id in image_map for image_id in sample_ids):
        raise ValueError('The fixed real-image COCO validation cases are missing')
    result = ROOT / 'result'
    result.mkdir(exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix='.validate-', dir=result) as temporary:
        folder = Path(temporary)
        cpu_stage, gpu_stage = folder / 'cpu', folder / 'musa'
        cpu_stage.mkdir(); gpu_stage.mkdir()
        cpu, classes, prepare, cpu_decode = load(ROOT, torch.device('cpu'), coco['categories'], cpu_stage)
        gpu, gpu_classes, _, gpu_decode = load(ROOT, torch.device('musa:0'), coco['categories'], gpu_stage)
        assert classes == gpu_classes == {37:'sports ball', 43:'tennis racket'}
        with torch.inference_mode():
            for image_id in sample_ids:
                image = image_map[image_id]
                path = dataset / 'val2017' / image['file_name']
                tensor, shape = prepare(path)
                assert tensor.shape == (1,3,640,640) and tensor.dtype == torch.float32 and tensor.device.type == 'cpu'
                reference = cpu(tensor)
                candidate = gpu(tensor.to('musa:0'))
                torch.musa.synchronize()
                expected, actual = reference[0].cpu(), candidate[0].cpu()
                assert expected.shape == actual.shape == (1,14,8400)
                assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
                torch.testing.assert_close(actual[:,:4], expected[:,:4], atol=0.05, rtol=1e-4)
                torch.testing.assert_close(actual[:,4:], expected[:,4:], atol=1e-4, rtol=1e-3)
                cpu_detections = list(cpu_decode(reference, shape, image))
                gpu_detections = list(gpu_decode(candidate, shape, image))
                for detections in [cpu_detections, gpu_detections]:
                    assert 0 <= len(detections) <= 300
                    assert all(category in classes for category,_,_ in detections)
                    assert all(len(box)==4 and all(torch.isfinite(torch.tensor(float(value))) for value in [*box,score])
                               for _,box,score in detections)
                cases.append(dict(
                    image_id=image_id, file_name=image['file_name'], image_sha256=sha256(path),
                    input_shape=list(tensor.shape), output_shape=list(actual.shape),
                    bbox_max_absolute_difference=float((actual[:,:4]-expected[:,:4]).abs().max()),
                    score_max_absolute_difference=float((actual[:,4:]-expected[:,4:]).abs().max()),
                    cpu_predictions_after_nms=len(cpu_detections), musa_predictions_after_nms=len(gpu_detections),
                    cpu_predictions_by_category={str(category): sum(row[0] == category for row in cpu_detections)
                                                 for category in sorted(classes)},
                    musa_predictions_by_category={str(category): sum(row[0] == category for row in gpu_detections)
                                                  for category in sorted(classes)},
                ))
                print(cases[-1], flush=True)
        write_json(result / 'runtime_validation.json', dict(
            status='passed', model='Davidsv/CourtSide-Computer-Vision-v1',
            torch=torch.__version__, torch_musa=torch_musa.__version__,
            physical_device=os.environ.get('MUSA_VISIBLE_DEVICES'), physical_gpu=os.environ.get('MUSA_VISIBLE_DEVICES'),
            device_name=torch.musa.get_device_name(0),
            protocol='Original Ultralytics8.3.228 CPU FP32 Conv+BN fused model versus MUSA FP32 on identical real-image inputs; all10-class raw heads compared before NMS and two-class filtering',
            tolerances=dict(bbox_atol=0.05, bbox_rtol=1e-4, score_atol=1e-4, score_rtol=1e-3),
            tf32=False, annotations_sha256=sha256(annotation), cases=cases,
            model_info=read_json(gpu_stage / 'model_info.json'),
        ))
    print('Original CourtSide CPU/MUSA runtime comparison passed.', flush=True)


if __name__ == '__main__':
    main()
