from pathlib import Path
import sys,json,torch,io,py_compile
from collections import Counter
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoImageProcessor,ViTForImageClassification
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from face_data import FaceParquet
from output_format import score_run
from download_weights import FILES,matches

def main():
    torch.set_num_threads(1)
    for n,(size,h) in FILES.items():assert matches(p/'weights'/n,size,h),n
    proc=AutoImageProcessor.from_pretrained(p/'weights',local_files_only=True,use_fast=False)
    assert proc.size=={'height':224,'width':224} and proc.image_mean==[0.5]*3 and proc.image_std==[0.5]*3
    m,info=ViTForImageClassification.from_pretrained(p/'weights',local_files_only=True,use_safetensors=False,weights_only=True,attn_implementation='eager',output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    assert m.config.id2label=={0:'Real',1:'Fake'};m.eval()
    ds=FaceParquet(p.parents[3]/'dataset/140k-real-and-fake-faces/data',proc)
    assert ds.total_rows==20000 and dict(ds.source_counts)=={0:10000,1:10000}
    chosen=[];counts=Counter()
    for sid,t in ds.samples:
        if counts[t]<2:chosen.append((sid,t));counts[t]+=1
    assert len(chosen)==4
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as f:
        for sid,target in chosen:
            fname,index=sid.rsplit(':',1);index=int(index)
            with pq.ParquetFile(ds.data_dir/fname) as pf:
                off=index
                for group in range(pf.num_row_groups):
                    n=pf.metadata.row_group(group).num_rows
                    if off<n:break
                    off-=n
                table=pf.read_row_group(group,columns=['image','label']);b=table['image'][off].as_py()['bytes'];source=table['label'][off].as_py()
            assert source==target
            with Image.open(io.BytesIO(b)) as im:x=proc(images=im.convert('RGB'),return_tensors='pt')['pixel_values']
            assert x.shape==(1,3,224,224)
            with torch.inference_mode():z=m(pixel_values=x).logits
            assert z.shape==(1,2) and torch.isfinite(z).all()
            probs=z.softmax(1);values,ids=probs.sort(dim=1,descending=True,stable=True)
            f.write(json.dumps({'image':sid,'ground_truth_id':target,'source_label_id':source,'topk':[{'id':i,'label':m.config.id2label[i],'score':v} for i,v in zip(ids[0].tolist(),values[0].tolist())]})+'\n')
            print('CPU checked label',source,flush=True)
    ds.samples=chosen
    for source in ds.sources:source['selected_rows']=sum(sid.rsplit(':',1)[0]==source['file'] for sid,_ in chosen)
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,m.config,p.parents[3],{'device':'cpu','purpose':'preparation only; not GPU experiment'})
    rows=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    assert abs(scored['metrics']['top1_accuracy']-sum(row['topk'][0]['id']==row['ground_truth_id'] for row in rows)/4)<1e-12
    binary=json.loads((r/'binary_metrics.json').read_text());assert 0<=binary['roc_auc']<=1
    for f in [p/'inference.py',*list(a for a in (p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    checks={'state':'preparation_passed','gpu_experiment_started':False,'strict_checkpoint_load':True,'native_labels':m.config.id2label,'source_rows':20000,'class_counts':{'real':10000,'fake':10000},'label_generator_consistency_all_rows':True,'cpu_images':4,'finite_logits':True,'public_evaluator_passed':True,'binary_metrics_passed':True,'scoring_matches_native':True,'image_processor':proc.to_dict(),'sources':ds.sources}
    (p/'result/preparation/checks.json').write_text(json.dumps(checks,indent=2))
    (p/'weights/SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,(_,h) in FILES.items()))
    print(json.dumps({k:v for k,v in checks.items() if k not in ['image_processor','sources']}),flush=True)

if __name__=='__main__':main()
