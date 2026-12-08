"""Native 21841-class Swin inference with two explicitly qualified scoring scopes."""
import argparse
from collections import Counter
import hashlib,json
from pathlib import Path
import sys
from time import perf_counter

import torch
import torch_npu

from PIL import Image
from torch.utils.data import DataLoader,Dataset
from transformers import SwinForImageClassification,ViTImageProcessor

MODEL=Path(__file__).resolve().parents[1]
TASK=MODEL.parents[2]
sys.path.insert(0,str(TASK))
from evaluate import write
from output_format import publish
from device_runtime import execution_info, configure_backend


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def enumerate_samples(dataset,config,runtime,limit):
    index=read(dataset/'meta/class_to_idx.json')
    synsets=sorted(index)
    if len(index)!=1000 or any(index[w]!=i for i,w in enumerate(synsets)):
        raise ValueError('Expected standard ImageNet 1000-class WNID order')
    names=dict(line.split(maxsplit=1) for line in (dataset/'meta/LOC_synset_mapping.txt').read_text().splitlines())
    mapping_file=MODEL/'inference/map22kto1k.txt'
    if sha256(mapping_file)!=runtime['mapping']['sha256']:raise ValueError('Pinned official mapping hash mismatch')
    mapping=[int(x) for x in mapping_file.read_text().split()]
    if len(mapping)!=1000 or len(set(mapping))!=1000 or not all(0<=x<21841 for x in mapping):
        raise ValueError('Unexpected official mapping class space')
    normalize=lambda x:' '.join(x.replace('_',' ').casefold().split())
    legend_file=MODEL/'inference/native_label_space.json'
    if sha256(legend_file)!=runtime['mapping']['native_label_space_sha256']:raise ValueError('Native label legend hash mismatch')
    legend=read(legend_file)
    if len(legend)!=21841 or [r['id'] for r in legend]!=list(range(21841)):
        raise ValueError('Native output legend must cover exactly 21841 continuous logits')
    source_keys=sorted(config.id2label)
    if set(range(21843))-set(source_keys)!={9205,15027}:raise ValueError('Unexpected source label ID gaps')
    if [r['source_label_id'] for r in legend]!=source_keys:raise ValueError('Native legend/source order mismatch')
    if any(normalize(r['name'])!=normalize(config.id2label[r['source_label_id']]) for r in legend):
        raise ValueError('Native legend/source name mismatch')
    source_to_native={r['source_label_id']:r['id'] for r in legend}
    conflicts=[]
    for i,w in enumerate(synsets):
        target=legend[source_to_native[mapping[i]]]
        if target['synset']!=w or normalize(names[w])!=normalize(target['name']):conflicts.append(i)
    if conflicts!=[850] or synsets[850]!='n04399382' or mapping[850]!=5564:
        raise ValueError('Unexpected mapping ambiguity; no automatic fuzzy class matching is allowed')
    if normalize(config.id2label[5564].split(',')[0])!='chemise':raise ValueError('Expected documented teddy/chemise conflict')
    binding=[dict(imagenet_id=i,synset=w,imagenet_name=names[w],
                  native_id=None if i==850 else source_to_native[mapping[i]]) for i,w in enumerate(synsets)]
    files=[p for p in (dataset/'val').glob('*/*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')]
    files.sort(key=lambda p:(p.name,p.parent.name))
    counts=Counter(p.parent.name for p in files)
    if len(files)!=50000 or set(counts)!=set(index) or set(counts.values())!={50}:
        raise ValueError('Expected complete ImageNet validation: 50000 images, 50 per class')
    if limit>len(files):raise ValueError('limit exceeds the input dataset')
    if limit:files=files[:limit]
    rows=[(p,p.relative_to(dataset).as_posix(),index[p.parent.name]) for p in files]
    return rows,binding,legend


class ImageNetValidation(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        path,sid,label=self.rows[index]
        with Image.open(path) as source:image=source.convert('RGB')
        return image,sid,label


class PreprocessBatch:
    def __init__(self,processor):self.processor=processor
    def __call__(self,rows):
        images,ids,labels=zip(*rows)
        try:inputs=self.processor(images=list(images),return_tensors='pt')['pixel_values']
        finally:
            for image in images:image.close()
        return inputs,ids,labels


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='npu:0')
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if args.output.exists():parser.error('Output already exists')
    if not torch.npu.is_available():raise RuntimeError('NPU unavailable; no CPU fallback')
    runtime=read(MODEL/'inference/model_config.json');weights=MODEL/'weights';source=read(weights/'source.json')
    if source['repo_id']!=runtime['model_id'] or source['revision']!=runtime['revision']:
        raise ValueError('Checkpoint provenance mismatch')
    for name in runtime['download_files']:
        if source['artifact_sha256'][name]!=sha256(weights/name):raise ValueError('Checkpoint hash mismatch: '+name)
    kind,_,index=args.device.partition(':')
    if kind!='npu' or not (index or '0').isdigit():raise ValueError('Expected npu:N')
    index=int(index or '0');configure_backend();torch.npu.set_device(index);torch.manual_seed(0);device=torch.device('npu',index)
    processor=ViTImageProcessor.from_pretrained(weights,local_files_only=True)
    model,loading=SwinForImageClassification.from_pretrained(weights,local_files_only=True,use_safetensors=True,output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError('Incomplete native checkpoint load: '+str(loading))
    model=model.float().eval().to(device)
    if model.config.num_labels!=21841 or next(model.parameters()).device.type!='npu':raise RuntimeError('Wrong class head or device')
    rows,binding,legend=enumerate_samples(args.dataset,model.config,runtime,args.limit)
    allowed=[b['imagenet_id'] for b in binding if b['native_id'] is not None]
    native_candidates=torch.tensor([binding[i]['native_id'] for i in allowed],device=device)
    loader=DataLoader(ImageNetValidation(rows),batch_size=args.batch_size,num_workers=args.workers,
        shuffle=False,drop_last=False,collate_fn=PreprocessBatch(processor),pin_memory=False)
    raw=[];excluded=[];native_predictions=[];restricted_predictions=[];native_annotations=[];restricted_annotations=[]
    forward_seconds=warmup_seconds=0.0;started=perf_counter()
    print(f'NPU: {torch.npu.get_device_name(index)}; FP32; input images: {len(rows)}; native head: 21841',flush=True)
    with torch.inference_mode():
        for batch_index,(inputs,ids,labels) in enumerate(loader):
            if inputs.dtype!=torch.float32 or tuple(inputs.shape[1:])!=(3,224,224):raise ValueError('Expected native FP32 3x224x224 input')
            inputs=inputs.to(device)
            if batch_index==0:
                t=perf_counter()
                for _ in range(args.warmup):model(pixel_values=inputs)
                torch.npu.synchronize();warmup_seconds=perf_counter()-t
            torch.npu.synchronize();t=perf_counter();logits=model(pixel_values=inputs).logits;torch.npu.synchronize()
            forward_seconds+=perf_counter()-t
            if tuple(logits.shape)!=(len(ids),21841):raise RuntimeError('Wrong native output shape')
            values,indices=torch.softmax(logits.float(),dim=-1).topk(5,dim=-1)
            restricted_values,restricted_indices=torch.softmax(logits.index_select(1,native_candidates).float(),dim=-1).topk(5,dim=-1)
            values,indices=values.cpu().tolist(),indices.cpu().tolist()
            restricted_values,restricted_indices=restricted_values.cpu().tolist(),restricted_indices.cpu().tolist()
            for sid,label,ranked,scores,ranks2,scores2 in zip(ids,labels,indices,values,restricted_indices,restricted_values):
                label=int(label);native_label=binding[label]['native_id'];ranked2=[allowed[i] for i in ranks2]
                raw.append(dict(sample_id=sid,imagenet_label=label,native_ground_truth=native_label,prediction=ranked[0],topk=ranked,scores=scores))
                if native_label is None:
                    excluded.append(dict(sample_id=sid,imagenet_label=label,synset=binding[label]['synset'],reason=runtime['mapping']['reason']))
                    continue
                native_annotations.append(dict(sample_id=sid,label=native_label))
                restricted_annotations.append(dict(sample_id=sid,label=label))
                native_predictions.append(dict(sample_id=sid,prediction=ranked[0],topk=ranked,scores=scores))
                restricted_predictions.append(dict(sample_id=sid,prediction=ranked2[0],topk=ranked2,scores=scores2))
            if batch_index%20==0 or len(raw)==len(rows):print(f'{len(raw)}/{len(rows)} inputs; scored {len(native_predictions)}; excluded {len(excluded)}',flush=True)
    elapsed=perf_counter()-started-warmup_seconds
    if not args.limit and (len(native_predictions)!=49950 or len(excluded)!=50):raise RuntimeError('Wrong full scoring coverage')
    if not native_predictions:raise ValueError('No semantically mapped samples in selected scope')
    native_categories=legend
    restricted_categories=[dict(id=i,name=binding[i]['imagenet_name'],synset=binding[i]['synset']) for i in allowed]
    execution=dict(device=str(device),dtype='float32',architecture='SwinForImageClassification',torch=torch.__version__,
        npu_runtime=torch_npu.__version__,batch_size=args.batch_size,workers=args.workers,images=len(rows),
        forward_seconds=forward_seconds,timed_batches=len(loader),warmup_iterations=args.warmup,backend_settings=execution_info(),
        end_to_end_seconds_excluding_warmup=elapsed)
    metadata=dict(model=runtime['model_id'],dataset='ImageNet2012/val',qualification='synset_mapped_validation_subset',
        revision=source['revision'],weight_sha256=source['artifact_sha256'],native_execution=[execution],
        preprocessing=processor.to_dict(),actual_input_size=[3,224,224],checkpoint_loading=loading,
        selection=dict(full_input=not bool(args.limit),input_images=len(rows),scored_images=len(native_predictions),excluded_images=len(excluded)),
        class_mapping=runtime['mapping'],limitations=[
            'Teddy bear n04399382 has no semantically matching native class; official homonym mapping to chemise is rejected.',
            'Full input uses 50000 images, while accuracy scores only 49950 images from 999 matched classes.',
            'Restricted candidate ranking is a separate evaluation scope, not native global ranking or a fine-tuned 1K model.',
            'Forward timing includes all input images; mapping and candidate ranking are outside the timer.'])
    args.output.mkdir(parents=True)
    publish(args.output/'global-21841',dict(categories=native_categories,samples=native_annotations),native_predictions,
        dict(metadata,conversion=dict(ranking='native_global_21841',restricted_candidates=False,score_type='softmax_probability')))
    publish(args.output/'restricted-999',dict(categories=restricted_categories,samples=restricted_annotations),restricted_predictions,
        dict(metadata,conversion=dict(ranking='restricted_to_999_semantically_matched_imagenet_classes',restricted_candidates=True,score_type='restricted_softmax_probability')))
    write(args.output/'native_predictions_all.json',raw);write(args.output/'excluded_samples.json',excluded)
    write(args.output/'execution.json',metadata)


if __name__=='__main__':main()
