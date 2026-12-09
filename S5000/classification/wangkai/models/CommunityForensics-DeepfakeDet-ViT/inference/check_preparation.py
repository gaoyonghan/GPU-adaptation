from pathlib import Path
import sys,json,torch,io,subprocess,py_compile
from collections import Counter
from types import SimpleNamespace
import pyarrow.parquet as pq
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor,ViTForImageClassification
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from cifake_data import CIFAKEParquet
from output_format import score_run
from download_weights import FILES,matches

def main():
    torch.set_num_threads(1)
    for n,(size,digest) in FILES.items():assert matches(p/'weights'/n,size,digest),n
    processor=AutoImageProcessor.from_pretrained(p/'weights',local_files_only=True,use_fast=False)
    assert processor.__class__.__name__=='CLIPImageProcessor'
    assert processor.size=={'shortest_edge':440} and processor.do_center_crop and processor.crop_size=={'height':384,'width':384}
    # Independent check: non-square input must be resized to 880x440, then cropped.
    im=Image.fromarray(np.random.default_rng(123).integers(0,256,(100,200,3),dtype=np.uint8))
    manual=im.resize((880,440),Image.Resampling.BICUBIC).crop((248,28,632,412))
    arr=np.asarray(manual).astype(np.float32)/255
    arr=(arr-np.array(processor.image_mean,dtype=np.float32))/np.array(processor.image_std,dtype=np.float32)
    got=processor(images=im,return_tensors='pt')['pixel_values'][0].numpy()
    diff=float(np.max(np.abs(got-arr.transpose(2,0,1))));assert diff<1e-5,diff
    model,info=ViTForImageClassification.from_pretrained(p/'weights',local_files_only=True,use_safetensors=True,attn_implementation='eager',output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    assert (model.config.num_labels,model.config.num_attention_heads,model.config.intermediate_size,model.config.hidden_size)==(1,6,1536,384)
    model.eval();ds=CIFAKEParquet(p.parents[3]/'dataset/CIFAKE',processor)
    assert ds.total_rows==20000 and dict(ds.source_counts)=={0:10000,1:10000}
    chosen=[];counts=Counter()
    for sid,target in ds.samples:
        if counts[target]<2:chosen.append((sid,target));counts[target]+=1
    assert len(chosen)==4
    labels={0:'REAL',1:'FAKE'}
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as out:
        for sid,target in chosen:
            fname,index=sid.rsplit(':',1);index=int(index)
            with pq.ParquetFile(ds.data_dir/fname) as pf:
                off=index
                for group in range(pf.num_row_groups):
                    count=pf.metadata.row_group(group).num_rows
                    if off<count:break
                    off-=count
                table=pf.read_row_group(group,columns=['image','label'])
                content=table['image'][off].as_py()['bytes'];source=table['label'][off].as_py()
            assert ds.mapping['source_to_model'][str(source)]==target
            with Image.open(io.BytesIO(content)) as image:pixels=processor(images=image.convert('RGB'),return_tensors='pt')['pixel_values']
            assert pixels.shape==(1,3,384,384)
            with torch.inference_mode():z=model(pixel_values=pixels).logits
            assert z.shape==(1,1) and torch.isfinite(z).all()
            fake=torch.sigmoid(z[:,0]);scores,ids=torch.stack([1-fake,fake],1).sort(dim=1,descending=True,stable=True)
            out.write(json.dumps({'image':sid,'ground_truth_id':target,'source_label_id':source,'fake_probability':fake.item(),'topk':[{'id':i,'label':labels[i],'score':v} for i,v in zip(ids[0].tolist(),scores[0].tolist())]})+'\n')
            print('CPU checked source label',source,flush=True)
    # Boundary test for the single-logit conversion and tie handling.
    z=torch.tensor([-2.,0.,2.]);fake=torch.sigmoid(z)
    assert torch.stack([1-fake,fake],1).argmax(1).tolist()==[0,0,1]
    ds.samples=chosen
    for source in ds.sources:source['selected_rows']=sum(sid.rsplit(':',1)[0]==source['file'] for sid,_ in chosen)
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,SimpleNamespace(num_labels=2,id2label=labels),p.parents[3],{'device':'cpu','purpose':'preparation only; not GPU experiment'})
    native=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    assert abs(scored['metrics']['top1_accuracy']-sum(x['topk'][0]['id']==x['ground_truth_id'] for x in native)/4)<1e-12
    b=json.loads((r/'binary_metrics.json').read_text());assert 0<=b['roc_auc']<=1
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    result={'state':'preparation_passed','gpu_experiment_started':False,'checkpoint_strict_load':True,'source_rows':20000,'source_counts':{'FAKE':10000,'REAL':10000},'cpu_images':4,'single_logit_checked':True,'threshold_boundary_checked':True,'public_evaluator_passed':True,'binary_metrics_passed':True,'non_square_preprocessing_max_abs_error':diff,'processor':processor.to_dict(),'sources':ds.sources}
    (p/'result/preparation/checks.json').write_text(json.dumps(result,indent=2))
    (p/'weights/SHA256SUMS').write_text(''.join(f'{digest}  {n}\n' for n,(_,digest) in FILES.items()))
    print(json.dumps({k:v for k,v in result.items() if k not in ['processor','sources']}),flush=True)

if __name__=='__main__':main()
