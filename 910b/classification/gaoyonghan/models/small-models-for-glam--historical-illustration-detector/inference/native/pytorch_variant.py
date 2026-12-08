"""PyTorch variant shared with MX, adapted for Ascend 910B; original baseline retained."""
import argparse, hashlib, importlib.metadata, importlib.util, json, os, sys, time
from pathlib import Path
import re

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)

def load_module(path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('variant_backend', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

class DeviceEvidence:
    """Check real parameters and first forward tensors; never infer NPU use from CLI."""
    def __init__(self, out, device):
        self.out, self.device, self.evidence = out, device, None

    def attach(self, model):
        import torch
        def tensors(value):
            if torch.is_tensor(value):
                yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from tensors(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from tensors(item)
        def before(module, args, kwargs):
            parameter = next(module.parameters())
            inputs = list(tensors((args, kwargs)))
            expected = torch.device(self.device)
            if parameter.device != expected or not inputs or any(t.device != expected for t in inputs):
                raise RuntimeError('Actual model/input device differs from requested NPU')
            self.evidence = dict(requested=self.device, parameter_device=str(parameter.device),
                                 parameter_dtype=str(parameter.dtype),
                                 input_devices=sorted({str(t.device) for t in inputs}))
        def after(module, args, kwargs, output):
            outputs = list(tensors(output))
            if not outputs or any(t.device != torch.device(self.device) for t in outputs):
                raise RuntimeError('Actual forward output is not on requested NPU')
            self.evidence.update(output_devices=sorted({str(t.device) for t in outputs}),
                                 npu_name=torch.npu.get_device_name(self.device), verified=True)
            save(self.out / 'device_evidence.json', self.evidence)
            for handle in handles:
                handle.remove()
        handles = [model.register_forward_pre_hook(before, with_kwargs=True),
                   model.register_forward_hook(after, with_kwargs=True)]

def rewritten(text, cfg):
    for old, new in cfg.get('path_rewrites', {}).items():
        text = text.replace(old, new)
    return text

def imagein(project, cfg, phase, device, checkpoint, receipt, out, evidence):
    backend = load_module(Path(__file__).parent / 'run_m83_imagein.py')
    spec = json.loads(rewritten((Path(backend.__file__).parent / 'models_m83.json').read_text(), cfg))
    original = json.loads(json.dumps(spec))
    spec.update(model_path=str(checkpoint), model_files_sha256={n: x['sha256'] for n, x in receipt['files'].items()},
                inference='Author FP32 PyTorch weights; slow AutoImageProcessor; batch1; argmax; NPU',
                weight_note='Explicit float checkpoint variant; original quantized baseline retained')
    backend.validate_data(spec)
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    model, loading = AutoModelForImageClassification.from_pretrained(checkpoint, local_files_only=True, output_loading_info=True)
    if any(loading.get(k) for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys']):
        raise ValueError(f'Inexact checkpoint loading: {loading}')
    model = model.to(device).eval()
    evidence.attach(model)
    save(out / 'protocol.json', dict(original=original, selected=spec, backend_sha256=sha(Path(backend.__file__))))
    targets, predictions = [], []
    limit = spec['images'] if phase == 'full' else 10
    from classification_capture import snapshot_gt
    from itertools import islice
    snapshot_gt(out, [dict(id=r['id'], target=spec['id_to_label'].index(r['choice']))
                      for r in islice(backend.rows(spec), limit)])
    forward_seconds = 0.0
    started = time.perf_counter()
    with (out / 'predictions.jsonl').open('w') as stream, torch.inference_mode():
        for row in backend.rows(spec, with_images=True):
            if len(targets) == limit:
                break
            inputs, image_hash = backend.inputs_for_row(row, processor)
            device_inputs = inputs.to(device)
            torch.npu.synchronize(device)
            tick = time.perf_counter()
            logits = model(**device_inputs).logits
            torch.npu.synchronize(device)
            forward_seconds += time.perf_counter() - tick
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError('Invalid logits')
            pred, target = int(logits.argmax(-1).item()), spec['id_to_label'].index(row['choice'])
            record = {k: row[k] for k in ['id', 'image', 'manifest_url', 'annotation_id', 'parquet_file', 'parquet_row_0based']}
            record.update(target_id=target, prediction_id=pred, image_sha256=image_hash,
                          target_label=row['choice'], prediction_label=spec['id_to_label'][pred],
                          logits=logits[0].cpu().tolist())
            stream.write(json.dumps(record, ensure_ascii=False) + '\n');stream.flush()
            targets.append(target);predictions.append(pred)
            if len(targets) % 100 == 0:
                print(f'83: {len(targets)}/{limit}', flush=True)
    save(out/'timing.json', {'forward_seconds':forward_seconds, 'inference_e2e_seconds':time.perf_counter()-started, 'timed_images':len(targets)})
    if len(targets) != limit:
        raise ValueError('Incomplete ImageIN coverage')
    save(out / 'metrics.json', dict(backend.score(targets, predictions), independent_test=False,
        official_reference_comparable=False, training_eval_overlap=spec['training_eval_overlap'],
        predictions_sha256=sha(out / 'predictions.jsonl')))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['full','smoke'],default='full')
    parser.add_argument('--device',default='npu:0')
    parser.add_argument('--output-root',type=Path,required=True)
    args=parser.parse_args()
    model=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(model/'inference/output_format'))
    project=model/'resources/runtime/project'
    sys.path.insert(0,str(model/'inference'))
    from model_paths import values
    mapping=values()
    cfg={'model_root':str(model/'weights'), 'dataset_root':mapping['__DATASET_ROOT__']}
    cfg['classification8_runtime_root']=str(model/'resources/runtime/assets/workspace/classification8_eval/.runtime')
    definition=json.loads((Path(__file__).parent/'pytorch_variant_definition.json').read_text())
    checkpoint=Path(cfg['model_root'])/definition['directory']
    out=args.output_root;out.mkdir(parents=True,exist_ok=True)
    receipt=(json.loads((checkpoint/'weight_source.json').read_text()) if (checkpoint/'weight_source.json').is_file() else definition)
    if sha(checkpoint/definition['weight']) != definition['weight_sha256']:
        raise ValueError('Variant checkpoint checksum mismatch')
    evidence=DeviceEvidence(out,args.device)
    state={'sequence':83,'variant':'pytorch_fp32','phase':args.phase,'state':'running','source':'MX PyTorch route; Ascend 910B','new_validation':True}
    save(out/'variant_status.json',state)
    try:
        import torch
        import torch_npu
        if not re.fullmatch(r'npu:[0-9]+', args.device) or not torch.npu.is_available():
            raise RuntimeError('An available Ascend npu:x device is required')
        torch.npu.set_device(args.device)
        torch.npu.matmul.allow_hf32 = False
        torch.npu.conv.allow_hf32 = False
        imagein(project, cfg, args.phase, args.device, checkpoint, receipt, out, evidence)
        state['state']='completed'
    except BaseException as exc:
        state.update(state='failed',error=repr(exc));raise
    finally:
        save(out/'variant_status.json',state)

if __name__=='__main__':main()
