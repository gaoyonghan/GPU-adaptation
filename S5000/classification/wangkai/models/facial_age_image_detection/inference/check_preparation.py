from pathlib import Path
import sys,json,torch,py_compile
from transformers import AutoImageProcessor,ViTForImageClassification
from torch.utils.data import DataLoader
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from age_data import AgeTest,age_to_id,LABELS
from output_format import score_run
from download_weights import FILES,matches

def main():
    torch.set_num_threads(1)
    for n,(size,h) in FILES.items():assert matches(p/'weights'/n,size,h)
    proc=AutoImageProcessor.from_pretrained(p/'weights',local_files_only=True,use_fast=False)
    m,info=ViTForImageClassification.from_pretrained(p/'weights',local_files_only=True,use_safetensors=True,attn_implementation='eager',output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    assert [m.config.id2label[i] for i in range(23)]==LABELS;m.eval()
    ds=AgeTest(p.parents[3]/'dataset/utkface',proc)
    assert len(ds)==23704 and len(ds.mapped_counts)==23 and min(ds.ages)==1 and max(ds.ages)==116
    assert age_to_id(90)==21 and age_to_id(91)==22 and age_to_id(116)==22
    chosen=[ds.samples[ds.ages.index(age)] for age in [1,20,90,91,116]];ds.samples=chosen
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as f:
        for i in range(len(ds)):
            x,t,sid=ds[i];assert x.shape==(3,224,224)
            with torch.inference_mode():z=m(pixel_values=x[None]).logits
            assert z.shape==(1,23) and torch.isfinite(z).all()
            values,ids=z.softmax(1).topk(5,dim=1)
            f.write(json.dumps({'image':sid,'ground_truth_id':t,'top5':[{'id':k,'label':m.config.id2label[k],'score':v} for k,v in zip(ids[0].tolist(),values[0].tolist())]})+'\n')
    assert sum(len(b[1]) for b in DataLoader(ds,batch_size=2,num_workers=2,multiprocessing_context='spawn'))==5
    ds.verify_sources_unchanged();scored=score_run(r,ds,m.config,p.parents[3],{'device':'cpu','purpose':'preparation only'})
    rows=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    for key,k in [('top1_accuracy',1),('top5_accuracy',5)]:assert abs(scored['metrics'][key]-sum(row['ground_truth_id'] in [v['id'] for v in row['top5'][:k]] for row in rows)/5)<1e-12
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    checks={'state':'preparation_passed','gpu_experiment_started':False,'strict_checkpoint_load':True,'source_rows':23704,'model_bins':23,'age_range':[1,116],'author_boundary_verified':True,'age90_target':'81-90','age91_plus_target':'90+','excluded_rows':0,'cpu_images':5,'cpu_boundary_ages':[1,20,90,91,116],'spawn_loader_passed':True,'public_evaluator_passed':True,'native_top1_top5_match':True,'sources':ds.sources}
    (p/'result/preparation/checks.json').write_text(json.dumps(checks,indent=2));(p/'weights/SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,(_,h) in FILES.items()));print(json.dumps(checks),flush=True)
if __name__=='__main__':main()
