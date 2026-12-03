"""Audit and summarize the full A100 YOLO26x COCO person run."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir',type=Path,required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
run=args.run_dir.resolve(strict=True)
assert run.parent==root/'result'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=read(run/'run.json');m=read(run/'standardized_detection/metrics.json')
gt=read(run/'standardized_detection/annotations.json');info=read(run/'model_info.json')
official_path=Path(os.environ['COCO2017_ROOT'])/'annotations/instances_val2017.json'
official=read(official_path)
assert r['model']=='yihong1120/Construction-Hazard-Detection' and r['device']=='cuda:0'
assert r['scope']=='full' and r['dataset']=='coco2017_val'
assert r['math_settings']==dict(dtype='float32',batch_size=1,tf32=False)
assert r['timing']['warmup_iterations']==20
assert len(r['completed_image_ids'])==5000 and len(gt['annotations'])==11004
assert gt['images']==official['images']
assert gt['categories']==[c for c in official['categories'] if c['id']==1]
assert gt['annotations']==[a for a in official['annotations'] if a['category_id']==1]
assert len({a['image_id'] for a in gt['annotations']})==2693
assert r['annotations_sha256']==sha(official_path)=='e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'
assert info['weight_sha256']=='e3d8ee5ca7ff00bbb888ee28f997952fa371a9f2904702c678e0a809fb43ce2c'
assert info['end2end'] and not info['nms'] and info['variant']=='YOLO26x PyTorch checkpoint'
assert info['category_mapping']==[dict(model_id=5,model_name='Person',category_id=1,category_name='person')]
assert m['scope']['completed_images']==5000 and m['scope']['categories']==1
rows=list(csv.DictReader((run/'forward_timings.csv').open()))
ids=sorted(i['id'] for i in official['images'])
assert [int(x['image_id']) for x in rows]==r['completed_image_ids']==ids
seconds=[float(x['forward_seconds']) for x in rows]
assert all(math.isfinite(s) and s>0 for s in seconds)
total=math.fsum(seconds);ms=1000*total/5000
assert total==r['timing']['total_forward_seconds'] and ms==r['timing']['average_forward_ms_per_image']
predictions=read(run/'predictions.json')
assert len(predictions)==r['prediction_count'] and all(p['category_id']==1 for p in predictions)
assert sha(run/'predictions.json')==r['predictions_sha256']==sha(run/'standardized_detection/predictions.json')
validation=read(root/'result/runtime_validation_a100.json')
assert validation['status']=='passed' and len(validation['cases'])==3
shutil.copyfile(root/'result/runtime_validation_a100.json',run/'runtime_validation_a100.json')
assert sha(root.parents[3]/'detection/evaluate.py')=='0269061cffb8a1c30c831fdf4601e6ef6160f289d495042dc8134a4383088c10'
environment={name:version(name) for name in ['torch','torchvision','ultralytics','numpy','opencv-python','pycocotools']}
environment.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
    physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),dtype='float32',batch_size=1,input_size=[640,640],tf32=False)
(run/'a100_environment.json').write_text(json.dumps(environment,indent=2)+'\n')
with (run/'a100_requirements.txt').open('w') as f:
    subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
snapshot=run/'evaluation_sources'
paths=[root/'inference.py',*sorted((root/'inference').glob('*.py')),
    root/'sources/run_a100.sh',root/'sources/validate_a100.py',Path(__file__),
    root/'sources/upstream/evaluate.py',root/'weights/source_manifest.json',root/'weights/class_names.txt']
for path in paths:
    dst=snapshot/path.relative_to(root);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dst)
(snapshot/'source_sha256.json').write_text(json.dumps({p.relative_to(snapshot).as_posix():sha(p)
    for p in sorted(snapshot.rglob('*')) if p.is_file() and p.name!='source_sha256.json'},indent=2)+'\n')
audit=dict(status='passed',images=5000,person_gt=11004,positive_images=2693,
    original_annotations_preserved=True,timing_sum_verified=True,predictions_sha256_verified=True,
    cpu_cuda_dense_output_validation='passed',metrics=m['metrics'],average_forward_ms_per_image=ms)
(run/'delivery_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
summary=f'''yihong1120/Construction-Hazard-Detection | YOLO26x | A100
Dataset: COCO2017 val2017; all 5000 images; person only, 11004 GT / 2693 positive images.
Original 11-class network; model Person label5 maps to COCO person category1.
FP32, batch1, 640x640, TF32 disabled; 20 warmups excluded; native top300, no NMS.
AP (person): {m['metrics']['AP']*100:.6f}%
AP50 (person): {m['metrics']['AP50']*100:.6f}%
Mean synchronized pure forward: {ms:.6f} ms/image
S5000 reference: AP 33.918536%, AP50 54.556785%, forward 30.764979 ms/image.
Run: {run}
'''
(run/'summary.txt').write_text(summary)
(root/'result/latest_a100_run.txt').write_text(str(run)+'\n')
print(summary)
