#!/usr/bin/env python3
"""Outer loops, timing and archiving around the publisher's inference entry points."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import re
import time
import traceback
import zlib

from common import HERE, SOURCE, digest, fingerprint, locked, read_index, save, smoke_rows
from timing import ForwardTimer, synchronize

for key in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE']:
    os.environ[key] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def environment():
    import torch
    versions = {}
    for package in ['torch','torch-npu','torchvision','transformers','timm','Pillow','numpy','scikit-learn','pyarrow']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {'python':sys.version,'versions':versions,'npu_available':torch.npu.is_available(),'npu_device_count':torch.npu.device_count()}


def npu_snapshot(device):
    import torch
    return {'index': torch.device(device).index, 'name': torch.npu.get_device_name(device),
            'allocated_bytes': torch.npu.memory_allocated(device)}


def check(spec, manifest, smoke=False):
    root=Path(spec['model_path'])
    for name,item in spec['files'].items():
        p=root/name
        if not p.is_file() or p.stat().st_size!=item['size'] or digest(p)!=item['sha256']:
            raise ValueError(f'Model file missing or changed: {p}')
    for p,item in spec['data_containers'].items():
        stat=Path(p).stat()
        if stat.st_size!=item['size'] or stat.st_mtime_ns!=item['mtime_ns']:
            raise ValueError(f'Data container changed: {p}')
    for key in ['class_map','corrected_label_config']:
        if key in spec:
            p=spec[key] if key=='class_map' else spec[key]['path']
            expected=spec['class_map_sha256'] if key=='class_map' else spec[key]['sha256']
            if digest(p)!=expected:
                raise ValueError(f'Label mapping changed: {p}')
    source = manifest['sources']['timm']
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


def portable_validator(text):
    text = text.replace('import torch\n','import torch\nimport torch_npu\n',1)
    text = text.replace("parser.add_argument('--device', default='cuda', type=str,", "parser.add_argument('--device', default='npu:0', type=str,")
    text = text.replace("    if torch.cuda.is_available():\n        torch.backends.cuda.matmul.allow_tf32 = True\n        torch.backends.cudnn.benchmark = True\n\n    device = torch.device(args.device)", "    device = torch.device(args.device)\n    if device.type != 'npu' or device.index is None:\n        raise ValueError('NPU execution requires npu:x')\n    torch.npu.set_device(device)")
    text = text.replace("parser.add_argument('--num-gpu', type=int, default=1,\n                    help='Number of GPUS to use')\n","")
    text = text.replace("    if args.num_gpu > 1:\n        model = torch.nn.DataParallel(model, device_ids=list(range(args.num_gpu)))\n\n","")
    text = text.replace("        args.batch_size = batch_size * args.num_gpu  # multiply by num-gpu for DataParallel case","        args.batch_size = batch_size")
    text = text.replace("            if 'cuda' in args.device and torch.cuda.is_available():\n                torch.cuda.empty_cache()\n            elif \"npu\" in args.device and torch.npu.is_available():\n                torch.npu.empty_cache()", "            torch.npu.empty_cache()")
    text = text.replace("parser.add_argument('--fuser', default='', type=str,\n                    help=\"Select jit fuser. One of ('', 'te', 'old', 'nvfuser')\")\n","")
    text = text.replace('    if args.fuser:\n        set_jit_fuser(args.fuser)\n\n','')
    text = text.replace('decay_batch_step, check_batch_size_retry, ParseKwargs, reparameterize_model','decay_batch_step, check_batch_size_retry, ParseKwargs, reparameterize_model')
    text = text.replace('natural_key, setup_default_logging, set_jit_fuser,','natural_key, setup_default_logging,')
    for term in ('torch.cuda','cudnn','nvfuser','args.num_gpu','args.fuser','DataParallel'):
        if term in text:
            raise RuntimeError(f'Unsupported accelerator branch in timm validator: {term}')
    return text


def npu_timm_validator(path):
    """Use the NPU execution path of the verified timm validation snapshot."""
    import types
    validator = types.ModuleType('published_timm_validate')
    validator.__file__ = str(path)
    source = path.read_text()
    source = portable_validator(source)
    exec(compile(source, str(path), 'exec'), validator.__dict__)
    return validator


def native_timm(spec, rows, args, out):
    # Only the input view is temporary; predictions and metrics stay in out.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='csatv2-images-', dir=out) as staging:
        return _native_timm(spec, rows, args, out, Path(staging))


def _native_timm(spec, rows, args, out, folder):
    import torch
    import timm
    assert Path(timm.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), 'timm must be installed in the selected environment'
    assert timm.__version__ == '1.0.30.dev0', 'Wrong timm environment'
    path=SOURCE/'pytorch-image-models/validate.py'
    native = npu_timm_validator(path)
    native.utils.setup_default_logging()
    # A class-map preserves original output indices even for a 10-image smoke subset.
    for row in rows:
        image=folder/row['synset']/Path(row['path']).name
        image.parent.mkdir(parents=True,exist_ok=True)
        if not image.exists():
            image.symlink_to(row['path'])
    assert sum(1 for p in folder.glob('*/*') if p.is_file())==len(rows)
    command=['--data-dir',str(folder),'--model','local-dir:'+spec['model_path'],'--checkpoint',str(Path(spec['model_path'])/spec['weight']),
             '--class-map',spec['class_map'],'--num-classes',str(spec['num_output_classes']),
             '--device',args.device,'--batch-size',str(args.batch_size),'--workers',str(args.workers),'--log-freq','1000']
    native_args=native.parser.parse_args(command)
    captured={}
    create_model=native.create_model
    def observed_create(*a,**kw):
        start=time.perf_counter();model=create_model(*a,**kw)
        captured['construction_seconds']=time.perf_counter()-start
        captured['timer']=ForwardTimer(model,args.device);captured['timer'].active=True
        return model
    native.create_model=observed_create
    create_loader=native.create_loader
    class ObservedLoader:
        def __init__(self,loader): self.loader=loader
        def __len__(self): return len(self.loader)
        def __iter__(self):
            synchronize(args.device);start=time.perf_counter()
            try:
                yield from self.loader
            finally:
                synchronize(args.device);captured['evaluation_loop_seconds']=time.perf_counter()-start
    def observed_loader(*a,**kw): return ObservedLoader(create_loader(*a,**kw))
    native.create_loader=observed_loader
    load_checkpoint=native.load_checkpoint
    def observed_load(*a,**kw):
        start=time.perf_counter();result=load_checkpoint(*a,**kw)
        captured['checkpoint_load_seconds']=time.perf_counter()-start
        return result
    native.load_checkpoint=observed_load
    torch.npu.reset_peak_memory_stats(args.device)
    try:
        from classification_capture import accuracy_capture
        with accuracy_capture(native, out, rows):
            result=native.validate(native_args)
        timing=captured['timer'].summary(skip=1)  # exclude the evaluator's one native random-input warmup
        assert timing['timed_images']==len(rows)
        warmup=captured['timer'].summary()['batch_forward_seconds'][0]
        timing.update(warmup_batches=1,warmup_forward_seconds=warmup,
                      warmup_policy='Seeded timm random-input warmup',
                      model_load_seconds=captured['construction_seconds']+captured['checkpoint_load_seconds'],
                      evaluation_loop_seconds=captured['evaluation_loop_seconds'],inference_e2e_seconds=None,
                      e2e_unavailable_reason='Official evaluator interleaves loss and accuracy; preserve its loop without reimplementing it',
                      peak_allocated_bytes=torch.npu.max_memory_allocated(args.device),
                      timm_version=timm.__version__,evaluator_sha256=digest(path),native_arguments=command)
        result.update(scoring_source='Pinned timm validation with NPU device setup',units='top1/top5 in percent',
                      reference_comparison='not_officially_comparable' if spec['dataset_relation']!='original_exact' else 'manual_reference_required')
        return timing,result if args.phase=='full' else None
    finally:
        if 'timer' in captured: captured['timer'].close()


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
               'npu_at_start':npu_snapshot(args.device),'full_evaluation':False}
        save(status_path,state)
        started=time.perf_counter()
        try:
            rows=check(spec,manifest,smoke=args.phase=='smoke')
            if args.phase == 'smoke':
                rows = smoke_rows(rows)
            elif args.phase == 'full':
                smoke = args.smoke_root / 'smoke' / key / 'status.json'
                if not smoke.exists(): raise RuntimeError('Run the matching 10-image smoke phase first')
                s=json.loads(smoke.read_text())
                if s.get('status')!='partial_complete' or s.get('protocol_fingerprint')!=fp:
                    raise RuntimeError('Matching smoke protocol has not passed')
            from classification_capture import snapshot_gt
            snapshot_gt(out, rows)
            args.segment=str(time.time_ns())
            timing, metrics = native_timm(spec, rows, args, out)
            timing.update(run_wall_seconds_this_segment=time.perf_counter()-started,
                          npu_at_end=npu_snapshot(args.device),phase=args.phase,
                          performance_comparison_valid=False if args.phase=='smoke' else 'requires review of recorded NPU occupancy and matching batch/dtype/resolution')
            timing['backend_flags']={'npu_execution': True}
            save(out/'timing.json',timing)
            if metrics is not None: save(out/'metrics.json',metrics)
            state.update(status='partial_complete' if args.phase=='smoke' else 'prediction_only_complete' if spec['scoring']=='prediction_only' else 'complete',
                         images=len(rows),timing_file=str(out/'timing.json'),full_evaluation=args.phase=='full' and spec['scoring']!='prediction_only',
                         run_wall_seconds_this_segment=time.perf_counter()-started)
            save(status_path,state);return 0
        except Exception as error:
            state.update(status='failed',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
            save(status_path, state)
            traceback.print_exc();return 1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['preflight','smoke','full'],default='preflight')
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--smoke-root', type=Path)
    parser.add_argument('--device',default='npu:0')
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--warmup',type=int,default=10)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--variant')
    args=parser.parse_args()
    if args.batch_size<1 or args.warmup<1 or args.workers<1: parser.error('batch-size, warmup and workers must be positive')
    manifest=json.loads((HERE/'models.json').read_text())
    if len(manifest['models']) != 1:
        raise ValueError('Expected one model in this folder')
    spec=manifest['models'][0]
    if args.describe: print(json.dumps(spec,ensure_ascii=False,indent=2));return 0
    if spec.get('variants') and args.variant not in spec['variants']: parser.error('Choose one of the frozen --variant weight filenames, or use run_all.sh')
    if args.phase == 'preflight':
        rows = check(spec, manifest)
        print(f'Preflight verified {len(rows)} samples for m{spec["sequence"]}', flush=True)
        return 0
    if not re.fullmatch(r'npu:(0|[1-9][0-9]*)', args.device):
        parser.error('--device must name exactly one NPU (npu:x)')
    if args.output_root is None:
        parser.error('--output-root is required for smoke and full runs')
    if args.phase == 'full':
        if args.smoke_root is None:
            parser.error('--smoke-root is required for a full run')
        full_root = args.output_root.resolve()
        smoke_root = args.smoke_root.resolve()
        if full_root.is_relative_to(smoke_root) or smoke_root.is_relative_to(full_root):
            parser.error('smoke and full results must be in independent directories')
    import torch
    import torch_npu
    device_index = int(args.device.split(':')[1])
    if device_index >= torch.npu.device_count():
        parser.error(f'NPU is unavailable: {args.device}')
    torch.npu.set_device(args.device)
    return run_one(args, spec, manifest)


if __name__=='__main__':
    raise SystemExit(main())
