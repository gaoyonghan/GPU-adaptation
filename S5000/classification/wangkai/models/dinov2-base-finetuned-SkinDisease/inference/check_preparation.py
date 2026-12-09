from pathlib import Path
import sys,json,torch,py_compile
from collections import Counter
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor,Dinov2ForImageClassification
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from isic_data import ISICTest
from output_format import score_run
from download_weights import FILES,matches

def main():
    torch.set_num_threads(1)
    for n,(size,h) in FILES.items():assert matches(p/'weights'/n,size,h),n
    processor=AutoImageProcessor.from_pretrained(p/'weights',local_files_only=True,use_fast=False)
    assert processor.__class__.__name__=='BitImageProcessor' and processor.size=={'shortest_edge':256} and processor.crop_size=={'height':224,'width':224} and processor.do_center_crop
    m,info=Dinov2ForImageClassification.from_pretrained(p/'weights',local_files_only=True,use_safetensors=False,weights_only=True,attn_implementation='eager',output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    assert m.config.num_labels==31;m.eval()
    ds=ISICTest(p.parents[3]/'dataset/ISIC2018',processor)
    assert ds.available_rows==1512 and ds.total_rows==1252
    assert dict(ds.mapped_counts)=={12:171,26:909,0:93,25:44,30:35}
    assert all(m.config.id2label[t]==ds.target_names[c] for c,t in ds.mapping.items())
    chosen=[];seen=set()
    for sample in ds.samples:
        if sample[1] not in seen:chosen.append(sample);seen.add(sample[1])
    assert len(chosen)==5
    for i in range(len(ds)):
        x,t,sid=ds[i];assert x.shape==(3,224,224) and torch.isfinite(x).all()
    ds.samples=chosen
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as f:
        for i in range(len(ds)):
            x,target,sid=ds[i]
            with torch.inference_mode():z=m(pixel_values=x[None]).logits
            assert z.shape==(1,31) and torch.isfinite(z).all()
            scores,ids=z.softmax(1).topk(5,dim=1)
            f.write(json.dumps({'image':sid,'ground_truth_id':target,'top5':[{'id':k,'label':m.config.id2label[k],'score':v} for k,v in zip(ids[0].tolist(),scores[0].tolist())]})+'\n')
            print('CPU checked class',target,flush=True)
    loader=DataLoader(ds,batch_size=2,num_workers=2,multiprocessing_context='spawn')
    assert sum(len(batch[1]) for batch in loader)==5
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,m.config,p.parents[3],{'device':'cpu','purpose':'preparation only, not GPU or clinical evaluation'})
    rows=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    for metric,k in [('top1_accuracy',1),('top5_accuracy',5)]:
        expected=sum(row['ground_truth_id'] in [i['id'] for i in row['top5'][:k]] for row in rows)/5
        assert abs(scored['metrics'][metric]-expected)<1e-12
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    result={'state':'preparation_passed','gpu_experiment_started':False,'strict_checkpoint_load':True,'model_classes':31,'source_rows':1512,'eligible_images':1252,'evaluated_source_classes':5,'excluded_counts':ds.excluded_counts,'all_selected_images_decode_preprocess_checked':True,'cpu_model_images':5,'spawn_loader_passed':True,'all_31_outputs_retained':True,'public_evaluator_passed':True,'native_top1_top5_match':True,'mapping':ds.mapping,'target_names':ds.target_names,'processor':processor.to_dict(),'sources':ds.sources}
    (p/'result/preparation/checks.json').write_text(json.dumps(result,indent=2))
    (p/'weights/SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,(_,h) in FILES.items()))
    print(json.dumps({k:v for k,v in result.items() if k not in ['processor','sources']}),flush=True)

if __name__=='__main__':main()
