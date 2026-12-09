from pathlib import Path
import sys,json,torch,io,subprocess,py_compile
from collections import Counter
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoImageProcessor,SiglipForImageClassification
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from nsfw_data import NSFWParquet
from output_format import score_run
from download_weights import FILES,matches

def main():
    torch.set_num_threads(1)
    for n,(size,digest) in FILES.items():assert matches(p/'weights'/n,size,digest),n
    processor=AutoImageProcessor.from_pretrained(p/'weights',local_files_only=True,use_fast=False)
    model,info=SiglipForImageClassification.from_pretrained(p/'weights',local_files_only=True,use_safetensors=True,attn_implementation='eager',output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    model.eval()
    ds=NSFWParquet(p.parents[3]/'dataset/NSFW-MultiDomain-Classification',processor)
    assert [model.config.id2label[i] for i in range(5)]==ds.mapping['model_labels']
    full_counts=dict(ds.source_counts)
    chosen=[];seen=set()
    for sample in ds.samples:
        if sample[1] not in seen:chosen.append(sample);seen.add(sample[1])
    assert len(chosen)==5
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as out:
        for sample_id,target in chosen:
            fname,index=sample_id.rsplit(':',1);index=int(index)
            with pq.ParquetFile(ds.data_dir/fname) as pf:
                off=index
                for group in range(pf.num_row_groups):
                    count=pf.metadata.row_group(group).num_rows
                    if off<count:break
                    off-=count
                table=pf.read_row_group(group,columns=['image','label'])
                content=table['image'][off].as_py()['bytes'];label=table['label'][off].as_py()
            assert label==target
            with Image.open(io.BytesIO(content)) as image:pixels=processor(images=image.convert('RGB'),return_tensors='pt')['pixel_values']
            assert pixels.shape==(1,3,256,256)
            with torch.inference_mode():logits=model(pixel_values=pixels).logits
            assert logits.shape==(1,5) and torch.isfinite(logits).all()
            scores,ids=logits.softmax(1).sort(dim=1,descending=True,stable=True)
            out.write(json.dumps({'image':sample_id,'ground_truth_id':target,'source_label_id':label,'topk':[{'id':i,'label':model.config.id2label[i],'score':s} for i,s in zip(ids[0].tolist(),scores[0].tolist())]})+'\n')
            print('CPU checked label',target,flush=True)
    ds.samples=chosen;ds.mapped_counts=Counter(t for _,t in chosen)
    for source in ds.sources:
        source["selected_rows"]=sum(sid.rsplit(":",1)[0]==source["file"] for sid,_ in chosen)
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,model.config,p.parents[3],{'device':'cpu','purpose':'preparation only, not S5000 benchmark'})
    native=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    acc=sum(row['topk'][0]['id']==row['ground_truth_id'] for row in native)/5
    assert abs(scored['metrics']['top1_accuracy']-acc)<1e-12
    assert scored['metrics']['top5_accuracy']==1
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    result={'state':'preparation_passed','gpu_experiment_started':False,'checkpoint_strict_load':True,'cpu_images':5,'all_five_labels_checked':True,'finite_logits':True,'public_evaluator_passed':True,'native_scoring_matches':True,'source_rows':ds.total_rows,'source_label_counts':full_counts,'sources':ds.sources,'mapping':ds.mapping,'image_processor':processor.to_dict()}
    (p/'result/preparation/checks.json').write_text(json.dumps(result,indent=2))
    (p/'weights/SHA256SUMS').write_text(''.join(f'{digest}  {n}\n' for n,(_,digest) in FILES.items()))
    print(json.dumps({k:v for k,v in result.items() if k not in ['sources','mapping','image_processor']}),flush=True)

if __name__=='__main__':main()
