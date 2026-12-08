#!/usr/bin/env python3
"""Outer loops, timing and archiving around the publisher's inference entry points."""
import argparse
from collections import Counter
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import tempfile
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zlib

from common import HERE, SOURCE, Images, digest, fingerprint, locked, read_index, save, smoke_rows
from timing import ForwardTimer, synchronize

for key in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE']:
    os.environ[key] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_MODULES_CACHE', str(HERE/'.runtime/hf_modules'))
os.environ.setdefault('YOLO_CONFIG_DIR', str(HERE/'.runtime/yolo_config'))
os.environ.setdefault('MPLCONFIGDIR', str(HERE/'.runtime/matplotlib'))


def environment():
    import torch
    import torch_npu
    versions = {'torch-npu': torch_npu.__version__}
    for package in ['torch','torchvision','transformers','timm','Pillow','numpy','scikit-learn','pyarrow','ultralytics','mamba-ssm']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {'python':sys.version,'versions':versions,'npu_available':torch.npu.is_available()}


def gpu_snapshot():
    try:
        return subprocess.check_output(['npu-smi','info'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        return None


def check(spec, manifest, smoke=False):
    root=Path(spec['model_path'])
    for name,item in spec['files'].items():
        p=root/name
        if not p.is_file() or p.stat().st_size!=item['size'] or digest(p)!=item['sha256']:
            raise ValueError(f'Model file missing or changed: {p}')
    for p,item in spec['data_containers'].items():
        stat=Path(p).stat()
        # The recorded transfer timestamps were stored to whole seconds.
        if stat.st_size != item['size'] or int(stat.st_mtime_ns // 10**9) != item['mtime_ns'] // 10**9:
            raise ValueError(f'Data container changed: {p}')
    for key in ['class_map','corrected_label_config']:
        if key in spec:
            p=spec[key] if key=='class_map' else spec[key]['path']
            expected=spec['class_map_sha256'] if key=='class_map' else spec[key]['sha256']
            if digest(p)!=expected:
                raise ValueError(f'Label mapping changed: {p}')
    backend=spec['backend']
    source_key='timm' if backend=='timm_native' else 'ultralytics' if backend=='ultralytics_native' else None
    if source_key:
        source=manifest['sources'][source_key]
        from portable_source_revision import verified_source_revision
        verified_source_revision(source['path'], expected=source['commit'])
    rows=read_index(spec)
    # Validate selected image bytes only in smoke; retain full index validation.
    selected_rows = smoke_rows(rows) if smoke else rows
    for row in selected_rows:
        if 'path' in row:
            path=Path(row['path'])
            if not path.is_file(): raise ValueError(f'Missing selected image: {path}')
            if 'sha256' in row and digest(path)!=row['sha256']:
                raise ValueError(f'Image hash changed: {path}')
            if 'crc32' in row and zlib.crc32(path.read_bytes())!=row['crc32']:
                raise ValueError(f'Image CRC changed: {path}')
        if row['target'] is not None and not 0<=row['target']<spec['num_output_classes']:
            raise ValueError('Target is outside the full native head')
    return rows


def native_yolo(spec, rows, args, out, folder, source):
    import torch
    sys.path.insert(0, str(source))
    from ultralytics import YOLO
    start=time.perf_counter();model=YOLO(str(Path(spec['model_path'])/args.variant));load=time.perf_counter()-start
    expected=['Black','East Asian','Indian','Latino_Hispanic','Middle Eastern','Southeast Asian','White']
    normalize=lambda s:' '.join(s.lower().replace('_',' ').split())
    if [normalize(model.names[i]) for i in range(7)]!=[normalize(s) for s in expected]:
        raise ValueError('YOLO native race output order differs from the frozen FairFace mapping')
    reader = Images()
    for row in rows:
        path=folder/'val'/f'{row["target"]:02d}_{expected[row["target"]]}'/(fingerprint(row['id'])+'.jpg')
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists(): path.write_bytes(reader.raw(row))
    reader.close()
    assert sum(1 for p in (folder/'val').glob('*/*') if p.is_file())==len(rows)
    # The official classification validator reads class names from train/ even
    # for split=val. This alias supplies metadata; no training or split occurs.
    import shutil
    metadata = folder / 'train'
    if metadata.is_file():
        assert metadata.stat().st_size == 0, 'Unexpected training metadata file'
        metadata.unlink()
    if metadata.is_symlink():
        assert metadata.resolve() == (folder / 'val').resolve()
        metadata.unlink()
    metadata.mkdir(exist_ok=True)
    # The object-store mount materializes symlinks as zero-byte files. Supply
    # one identical validation image per class for metadata discovery only.
    # The native validator still evaluates the unchanged split=val dataset.
    for category in sorted((folder / 'val').iterdir()):
        if not category.is_dir(): continue
        candidates = sorted(p for p in category.iterdir() if p.is_file())
        assert candidates, 'Empty validation class'
        destination = metadata / category.name / candidates[0].name
        destination.parent.mkdir(exist_ok=True)
        if not destination.exists(): shutil.copyfile(candidates[0], destination)
        assert destination.read_bytes() == candidates[0].read_bytes()

    torch.npu.reset_peak_memory_stats(args.device)
    synchronize(args.device)
    start=time.perf_counter()
    from classification_capture import yolo_validator
    result=model.val(validator=yolo_validator(out, rows, fingerprint),data=str(folder),split='val',imgsz=224,batch=args.batch_size,device=args.device,
                     workers=args.workers,half=False,plots=False,save_json=False,project=str(out),name='native_val',exist_ok=False)
    synchronize(args.device)
    elapsed=time.perf_counter()-start
    speed=result.speed
    timing={'model_load_seconds':load,'native_validation_wall_seconds':elapsed,'timed_images':len(rows),
            'dataset_metadata_alias':'one identical validation image per class under train for metadata; evaluation split=val unchanged',
            'forward_seconds':speed['inference']*len(rows)/1000,'forward_amortized_ms_per_image':speed['inference'],
            'forward_images_per_second':1000/speed['inference'],
            'native_speed_ms_per_image':speed,'forward_method':'Ultralytics Profile on NPU','inference_e2e_seconds':None,
            'e2e_unavailable_reason':'Use publisher validator speed fields; its wall time includes setup and scoring',
            'peak_allocated_bytes':torch.npu.max_memory_allocated(args.device)}
    metrics={k:float(v) for k,v in result.results_dict.items()}
    metrics.update(scoring_source='Ultralytics ClassificationValidator',reference_comparison='manual_reference_required')
    return timing,metrics if args.phase=='full' else None


def run_one(args, spec, manifest):
    key=f'm{spec["sequence"]}'+('-'+Path(args.variant).stem if args.variant else '')
    out=args.output_root/args.phase/key
    out.mkdir(parents=True,exist_ok=True)
    with locked(out/'.lock'):
        status_path=out/'status.json'
        if spec['status'] in ['blocked','skipped']:
            save(status_path,{'sequence':spec['sequence'],'status':spec['status'],'reason':spec['reason']})
            return 0 if spec['status']=='skipped' else 2
        env=environment()
        code={p.name:digest(p) for p in HERE.glob('*.py')}
        protocol={'model':spec['protocol_fingerprint'],'code':code,'environment':env,'device':args.device,
                  'batch_size':args.batch_size,'warmup':args.warmup,'workers':args.workers,'variant':args.variant}
        fp=fingerprint(protocol)
        previous=json.loads(status_path.read_text()) if status_path.exists() else None
        if previous and previous.get('protocol_fingerprint') not in [None,fp]:
            raise ValueError('Protocol/code/environment changed: use a new --output-root; old results preserved')
        if previous and previous.get('status') in ['complete','partial_complete','prediction_only_complete']:
            if not (out/'timing.json').exists():
                raise ValueError('Completed result is missing timing.json')
            if previous['status']=='complete' and not (out/'metrics.json').exists():
                raise ValueError('Completed evaluation is missing metrics.json')
            print(f'{key}: already finished this phase',flush=True);return 0
        state={'sequence':spec['sequence'],'model_id':spec['model_id'],'variant':args.variant,'phase':args.phase,
               'protocol_fingerprint':fp,'protocol':protocol,'model_manifest':spec,'status':'running',
               'gpu_at_start':gpu_snapshot(),'full_evaluation':False}
        save(status_path,state)
        started=time.perf_counter()
        try:
            rows=check(spec,manifest,smoke=args.phase=='smoke')
            if args.phase=='preflight':
                state.update(status='preflight_ready',images=len(rows));save(status_path,state);return 0
            import torch
            if not env['npu_available']:
                raise RuntimeError('Ascend NPU unavailable')
            torch.npu.set_device(args.device)
            if args.phase=='smoke': rows=smoke_rows(rows)
            elif args.phase=='full':
                smoke=args.smoke_root/'smoke'/key/'status.json'
                if not smoke.exists(): raise RuntimeError('Run the matching 10-image smoke phase first')
                s=json.loads(smoke.read_text())
                if s.get('status')!='partial_complete' or s.get('protocol_fingerprint')!=fp:
                    raise RuntimeError('Matching smoke protocol has not passed')
            from classification_capture import snapshot_gt
            snapshot_gt(out, rows)
            args.segment=str(time.time_ns())
            if spec['backend'] != 'ultralytics_native':
                raise ValueError('Unexpected backend in the FairFace manifest')
            source = Path(manifest['sources']['ultralytics']['path'])
            with tempfile.TemporaryDirectory(prefix='fairface-') as folder:
                timing, metrics = native_yolo(spec, rows, args, out, Path(folder), source)
            timing.update(run_wall_seconds_this_segment=time.perf_counter()-started,
                          gpu_at_end=gpu_snapshot(),phase=args.phase,
                          performance_comparison_valid=False if args.phase=='smoke' else 'requires review of recorded GPU co-tenancy and matching batch/dtype/resolution')
            save(out/'timing.json',timing)
            if metrics is not None: save(out/'metrics.json',metrics)
            state.update(status='partial_complete' if args.phase=='smoke' else 'prediction_only_complete' if spec['scoring']=='prediction_only' else 'complete',
                         images=len(rows),timing_file=str(out/'timing.json'),full_evaluation=args.phase=='full' and spec['scoring']!='prediction_only',
                         run_wall_seconds_this_segment=time.perf_counter()-started)
            save(status_path,state);return 0
        except Exception as error:
            state.update(status='failed',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
            save(out/f'failure-{time.time_ns()}.json',state);save(status_path,state)
            traceback.print_exc();return 1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['preflight','smoke','full'],default='preflight')
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--output-root',type=Path,default=Path('/data/lijianxu/classification/gaoyonghan/models/Anzhc--Race-Classification-FairFace-YOLOv8/resources/runtime/assets/workspace/results/classification171_200_v1'))
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--smoke-root', type=Path)
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--warmup',type=int,default=10)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--variant')
    args=parser.parse_args()
    if not re.fullmatch(r'npu:(0|[1-9][0-9]*)', args.device):
        parser.error('--device must name exactly one NPU (npu:x)')
    if args.phase == 'full':
        if args.smoke_root is None:
            parser.error('--smoke-root is required for full inference')
        args.smoke_root = args.smoke_root.resolve()
        output = args.output_root.resolve()
        if output.is_relative_to(args.smoke_root) or args.smoke_root.is_relative_to(output):
            parser.error('smoke and full results must be in independent directories')
    if args.batch_size<1 or args.warmup<1 or args.workers<1: parser.error('batch-size, warmup and workers must be positive')
    manifest=json.loads((HERE/'models.json').read_text())
    if len(manifest['models']) != 1:
        raise ValueError('Expected one model in this folder')
    spec=manifest['models'][0]
    if args.describe: print(json.dumps(spec,ensure_ascii=False,indent=2));return 0
    if spec.get('variants') and args.variant not in spec['variants']: parser.error('Choose one of the frozen --variant weight filenames, or use run_all.sh')
    return run_one(args,spec,manifest)


if __name__=='__main__':
    raise SystemExit(main())
