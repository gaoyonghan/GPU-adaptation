from pathlib import Path
import sys,json,torch,io,py_compile
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoImageProcessor,SiglipForImageClassification
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from food_data import FoodParquet
from output_format import score_run
from download_weights import FILES,matches

def main():
    torch.set_num_threads(1)
    for n,(size,h) in FILES.items():assert matches(p/'weights'/n,size,h),n
    proc=AutoImageProcessor.from_pretrained(p/'weights',local_files_only=True,use_fast=False)
    assert proc.__class__.__name__=='SiglipImageProcessor' and proc.size=={'height':224,'width':224}
    m,info=SiglipForImageClassification.from_pretrained(p/'weights',local_files_only=True,use_safetensors=True,attn_implementation='eager',output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    assert m.config.num_labels==101;m.eval()
    ds=FoodParquet(p.parents[3]/'dataset/Food-101',proc)
    assert ds.total_rows==25250 and dict(ds.source_counts)=={i:250 for i in range(101)}
    assert [m.config.id2label[i] for i in range(101)]==ds.mapping['model_labels']
    chosen=[ds.samples[i] for i in [0,8417,16834,25249]]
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
                table=pf.read_row_group(group,columns=['image','label']);raw=table['image'][off].as_py()['bytes'];source=table['label'][off].as_py()
            assert ds.mapping['source_to_model'][str(source)]==target
            with Image.open(io.BytesIO(raw)) as im:x=proc(images=im.convert('RGB'),return_tensors='pt')['pixel_values']
            assert x.shape==(1,3,224,224)
            with torch.inference_mode():z=m(pixel_values=x).logits
            assert z.shape==(1,101) and torch.isfinite(z).all()
            values,ids=z.softmax(1).sort(dim=1,descending=True,stable=True);values,ids=values[:,:5],ids[:,:5]
            f.write(json.dumps({'image':sid,'ground_truth_id':target,'source_label_id':source,'topk':[{'id':i,'label':m.config.id2label[i],'score':v} for i,v in zip(ids[0].tolist(),values[0].tolist())]})+'\n')
            print('CPU checked',sid,flush=True)
    ds.samples=chosen
    for source in ds.sources:source['selected_rows']=sum(sid.rsplit(':',1)[0]==source['file'] for sid,_ in chosen)
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,m.config,p.parents[3],{'device':'cpu','purpose':'preparation check; not GPU experiment'})
    rows=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    for metric,k in [('top1_accuracy',1),('top5_accuracy',5)]:
        expected=sum(row['ground_truth_id'] in [i['id'] for i in row['topk'][:k]] for row in rows)/4
        assert abs(scored['metrics'][metric]-expected)<1e-12
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    checks={'state':'preparation_passed','gpu_experiment_started':False,'strict_checkpoint_load':True,'model_classes':101,'all_class_names_matched':True,'source_split':'validation','source_rows':25250,'images_per_class':250,'cpu_images':4,'cpu_shards_covered':3,'finite_logits':True,'public_evaluator_passed':True,'native_top1_top5_match':True,'image_processor':proc.to_dict(),'sources':ds.sources,'label_mapping':ds.mapping}
    (p/'result/preparation/checks.json').write_text(json.dumps(checks,indent=2))
    (p/'weights/SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,(_,h) in FILES.items()))
    print(json.dumps({k:v for k,v in checks.items() if k not in ['image_processor','sources','label_mapping']}),flush=True)

if __name__=='__main__':main()
