"""Pinned native Hugging Face classifier, FP32 NPU, original trained head."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
import torch_npu

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL = Path(__file__).resolve().parents[1]
TASK = MODEL.parents[2]
sys.path.insert(0, str(TASK))
from output_format import publish
from device_runtime import execution_info, configure_backend


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


class Samples(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, sid, label = self.rows[i]
        with Image.open(p) as img:
            image = img.convert('RGB')
        return image, sid, label


class Batch:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        images, ids, labels = zip(*rows)
        try:
            pixels = self.processor(images=list(images), return_tensors='pt')['pixel_values']
        finally:
            for image in images:
                image.close()
        return pixels, ids, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or not torch.npu.is_available():
        raise RuntimeError('Output already exists or NPU unavailable')
    cfg = read(MODEL / 'inference/model_config.json')
    weights = MODEL / 'weights'
    source = read(weights / 'source.json')
    if source['repo_id'] != cfg['model_id'] or source['revision'] != cfg['revision']:
        raise ValueError('Unexpected checkpoint provenance')
    for name, metadata in cfg['weight_artifacts'].items():
        if sha256(weights / name) != source['artifact_sha256'][name]:
            raise ValueError('Checkpoint checksum mismatch: ' + name)
    device = torch.device(args.device)
    if device.type != 'npu':
        raise ValueError('This entry requires an NPU, with no CPU fallback')
    configure_backend();torch.npu.set_device(device.index)
    torch.manual_seed(0)
    mode=cfg.get('output_mode','softmax')
    if mode in ('timm','torchscript'):
        from custom_runtime import load_native
        model,processor,loading=load_native(weights,cfg)
    elif mode=='age_gender':
        from model_age_gender import AgeGenderViTModel
        model,loading=AgeGenderViTModel.from_pretrained(weights,local_files_only=True,
            use_safetensors=cfg['weight_file'].endswith('.safetensors'),output_loading_info=True,
            attn_implementation='eager')
    else:
        model, loading = AutoModelForImageClassification.from_pretrained(weights, local_files_only=True,
            use_safetensors=cfg['weight_file'].endswith('.safetensors'), output_loading_info=True,
            attn_implementation='eager')
    if mode not in ('timm','torchscript'):
        processor=AutoImageProcessor.from_pretrained(weights,local_files_only=True,use_fast=False)
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('Native checkpoint did not load completely: ' + str(loading))
    model = model.float().eval().to(device)
    expected_labels = cfg['native_labels']
    actual_labels = {str(k):v for k,v in model.config.id2label.items()}
    if actual_labels != expected_labels or model.config.num_labels != len(expected_labels):
        raise ValueError('Original trained label space changed')
    evaluation_labels=cfg.get('evaluation_labels',actual_labels)
    inverse = {v:int(k) for k,v in evaluation_labels.items()}
    if len(inverse) != len(evaluation_labels):
        raise ValueError('Native label names are ambiguous')
    data_source_path = args.dataset / 'meta/source.json'
    data_path = args.dataset / 'meta/samples.json'
    data_source, samples = read(data_source_path), read(data_path)
    if data_source['dataset_name'] != cfg['dataset_name'] or data_source['source'] != cfg['dataset_source']:
        raise ValueError('Unexpected evaluation dataset provenance')
    if sha256(data_path) != data_source['samples_sha256'] or len(samples) != data_source['selected_images']:
        raise ValueError('Evaluation scope changed')
    manifest_hash = sha256(data_source_path)
    rows = []
    for sample in samples:
        path = args.dataset / sample['relative_path']
        if args.dataset.resolve() not in path.resolve().parents or path.is_symlink() or sha256(path) != sample['sha256']:
            raise ValueError('Evaluation image changed: ' + sample['sample_id'])
        label = cfg['dataset_label_to_model_label'][sample['label']]
        rows.append((path, sample['sample_id'], inverse[label]))
    if len({r[1] for r in rows}) != len(rows) or args.limit > len(rows):
        raise ValueError('Invalid sample identities or limit')
    if not args.limit and data_source.get('preparation_complete',True) is not True:
        raise ValueError('Dataset is a compatibility fixture; prepare the complete original validation first')
    if args.limit:
        rows = rows[:args.limit]
    loader = DataLoader(Samples(rows), batch_size=args.batch_size, num_workers=args.workers,
        shuffle=False, drop_last=False, pin_memory=False, collate_fn=Batch(processor))
    predictions, annotations = [], []
    auxiliary=[]
    forward_seconds = warmup_seconds = 0.0
    input_shape = None
    print('NPU', torch.npu.get_device_name(device.index), 'FP32 images', len(rows), 'classes', len(actual_labels), flush=True)
    started = perf_counter()
    with torch.inference_mode():
        for batch_index, (inputs, ids, labels) in enumerate(loader):
            shape = list(inputs.shape[1:])
            if inputs.dtype != torch.float32 or shape != cfg['input_size']:
                raise ValueError('Native processor output differs: ' + str(shape))
            input_shape = shape
            inputs = inputs.to(device)
            if batch_index == 0:
                t = perf_counter()
                for _ in range(args.warmup):
                    model(inputs) if mode in ("timm","torchscript") else model(pixel_values=inputs)
                torch.npu.synchronize()
                warmup_seconds = perf_counter() - t
            torch.npu.synchronize()
            t = perf_counter()
            native_output=model(inputs) if mode in ("timm","torchscript") else model(pixel_values=inputs)
            logits=native_output if mode in ("timm","torchscript") else native_output.logits
            torch.npu.synchronize()
            forward_seconds += perf_counter() - t
            if tuple(logits.shape) != (len(ids), len(actual_labels)) or not torch.isfinite(logits).all().item():
                raise ValueError('Expected finite original classifier logits')
            if mode=='torchscript' and cfg.get('native_outputs_probabilities',False):
                probabilities=logits.float()
                if not torch.allclose(probabilities.sum(-1),torch.ones(len(ids),device=device),atol=1e-4):raise ValueError('Expected native probabilities')
            elif mode=='sigmoid_binary':
                probability=logits.float().sigmoid()[:,0]
                probabilities=torch.stack([1-probability,probability],dim=-1)
            elif mode=='age_gender':
                probability=logits.float()[:,1]
                if ((probability<0)|(probability>1)).any().item():
                    raise ValueError('Native gender head must already return sigmoid probabilities')
                probabilities=torch.stack([1-probability,probability],dim=-1)
                auxiliary.extend(dict(sample_id=sid,native_age_years=float(age)) for sid,age in zip(ids,logits[:,0].float().cpu().tolist()))
            else:
                probabilities=logits.float().softmax(dim=-1)
            scores, ranked = probabilities.topk(min(5, len(evaluation_labels)), dim=-1)
            for sid, truth, order, values in zip(ids, labels, ranked.cpu().tolist(), scores.cpu().tolist()):
                annotations.append(dict(sample_id=sid, label=int(truth)))
                predictions.append(dict(sample_id=sid, prediction=order[0], topk=order, scores=values))
            if batch_index % 20 == 0 or len(predictions) == len(rows):
                print('{}/{} images'.format(len(predictions), len(rows)), flush=True)
    elapsed = perf_counter() - started - warmup_seconds
    if sha256(data_source_path) != manifest_hash or sha256(data_path) != data_source['samples_sha256']:
        raise ValueError('Evaluation manifests changed during inference')
    metadata = dict(model=cfg['model_id'], dataset=cfg.get('dataset_display_name',cfg['dataset_name'] + '/test-matched'),
        qualification='smoke_subset' if args.limit else 'full_test', revision=source['revision'],
        weight_sha256=source['artifact_sha256'], checkpoint_loading=loading,
        preprocessing=processor.to_dict(), actual_input_size=input_shape,
        attention_implementation=model.config._attn_implementation,
        dataset_source=cfg['dataset_source'], dataset_scope=data_source,
        dataset_label_to_model_label=cfg['dataset_label_to_model_label'],
        output_mode=mode,evaluation_labels=evaluation_labels,
        native_execution=[dict(device=str(device), device_name=torch.npu.get_device_name(device.index),
            dtype='float32', architecture=type(model).__name__, torch=torch.__version__, npu_runtime=torch_npu.__version__,
            batch_size=args.batch_size, workers=args.workers, images=len(rows), forward_seconds=forward_seconds,
            timed_batches=len(loader), warmup_iterations=args.warmup, backend_settings=execution_info(),
            end_to_end_seconds_excluding_warmup=elapsed)],
        limitations=['External matched-label evaluation; no claim of reproducing author metrics.',
            'Original full output head retained; scores use all native candidates.',
            'Classes absent from dataset remain output candidates; dataset coverage is explicitly recorded.',
            'Per-image timing is amortized across the batch, not batch-size-one latency.'])
    if mode=='age_gender':
        metadata['limitations'].append('Top-1 is gender classification only. Both native heads ran; exact age MAE is not scored because this replacement dataset only has age bins.')
    publish(args.output, dict(categories=[dict(id=i, name=evaluation_labels[str(i)]) for i in range(len(evaluation_labels))],
        samples=annotations), predictions, metadata)
    if auxiliary:
        (args.output/'auxiliary_age_predictions.json').write_text(json.dumps(auxiliary,indent=2)+'\n')


if __name__ == '__main__':
    main()
