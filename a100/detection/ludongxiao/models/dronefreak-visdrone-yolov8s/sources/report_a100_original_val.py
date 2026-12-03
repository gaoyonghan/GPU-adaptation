"""Audit the full A100 run and print six-decimal metrics."""
from pathlib import Path
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
import subprocess
import sys

import torch

root=Path(__file__).resolve().parents[1]
state=json.loads((root/'result/latest_a100_original_run.json').read_text())
assert state['state']=='completed' and len(state['runs'])==1
run=Path(state['runs'][0]['run_dir'])
r=json.loads((run/'run.json').read_text())
m=json.loads((run/'standardized_detection/metrics.json').read_text())
gt=json.loads((run/'standardized_detection/annotations.json').read_text())
assert r['model']=='dronefreak/visdrone-yolov8s' and r['device']=='cuda:0' and r['scope']=='full'
assert r['dataset']=='visdrone2019-det-val-dronefreak_val'
assert len(r['completed_image_ids'])==548 and len(gt['annotations'])==38759 and len(gt['categories'])==11
assert {a['category_id'] for a in gt['annotations']}==set(range(1,11))
assert m['scope']['completed_images']==548 and m['scope']['categories']==11
rows=list(csv.DictReader((run/'forward_timings.csv').open()))
assert [int(row['image_id']) for row in rows]==r['completed_image_ids']
seconds=[float(row['forward_seconds']) for row in rows]
assert all(math.isfinite(s) and s>0 for s in seconds)
total=math.fsum(seconds);ms=1000*total/548
assert total==r['timing']['total_forward_seconds'] and ms==r['timing']['average_forward_ms_per_image']
assert hashlib.sha256((run/'predictions.json').read_bytes()).hexdigest()==r['predictions_sha256']
assert json.loads((run/'runtime_validation.json').read_text())['status']=='passed'
environment={name:version(name) for name in ['torch','torchvision','ultralytics','numpy','opencv-python','pycocotools']}
environment.update(gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
    physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),dtype='float32',batch_size=1,input_size=[1280,1280],tf32=False)
(run/'a100_environment.json').write_text(json.dumps(environment,indent=2)+'\n')
with (run/'a100_requirements.txt').open('w') as f:
    subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
summary=f'''dronefreak/visdrone-yolov8s | A100
Dataset: VisDrone2019-DET / val; 548 images, 38759 GT; 11 output classes, 10 with GT.
FP32, batch1, 1280x1280, TF32 disabled; 20 warmups excluded.
Same author YOLO labels and shared COCO bbox maxDets100 scorer as S5000.
AP: {m['metrics']['AP']*100:.6f}%
AP50: {m['metrics']['AP50']*100:.6f}%
Mean synchronized pure forward: {ms:.6f} ms/image
S5000 reference: AP 33.706798%, AP50 54.408080%, forward 11.803409 ms/image.
Run: {run}
'''
(run/'summary.txt').write_text(summary)
for path in [root/'sources/run_a100_original_val.sh',Path(__file__)]:
    destination=run/'evaluation_sources/sources'/path.name
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_bytes(path.read_bytes())
snapshot=run/'evaluation_sources'
(snapshot/'source_sha256.json').write_text(json.dumps({p.relative_to(snapshot).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(snapshot.rglob('*')) if p.is_file() and p.name!='source_sha256.json'},indent=2)+'\n')
(root/'result/latest_a100_run.txt').write_text(str(run)+'\n')
print(summary)
