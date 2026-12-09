from pathlib import Path
import sys,json,hashlib,torch,subprocess,py_compile
from transformers import AutoImageProcessor,ViTForImageClassification
from collections import Counter
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from indoor_data import IndoorTest
from output_format import score_run
from download_weights import matches,FILES

def main():
    torch.set_num_threads(1)
    for n,(size,digest) in FILES.items():assert matches(p/'weights'/n,size,digest),n
    processor=AutoImageProcessor.from_pretrained(p/'weights',local_files_only=True,use_fast=False)
    model,info=ViTForImageClassification.from_pretrained(p/'weights',local_files_only=True,use_safetensors=False,output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    assert model.config.id2label=={0:'Bathroom',1:'Bedroom',2:'DinningRoom',3:'Kitchen',4:'Laundry room',5:'Livingroom'}
    model.eval()
    ds=IndoorTest(p.parents[3]/'dataset/house-rooms/House_Room_Dataset',processor)
    assert ds.total_rows==5250
    selected=[];seen=set()
    for sample in ds.samples:
        if sample[1] not in seen:selected.append(sample);seen.add(sample[1])
    ds.samples=selected;ds.mapped_counts=Counter(t for _,t in selected);ds.sources[0]['selected_rows']=5
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as f:
        for i in range(len(ds)):
            x,t,name=ds[i]
            assert x.shape==(3,224,224)
            with torch.inference_mode():y=model(pixel_values=x[None]).logits
            assert y.shape==(1,6) and torch.isfinite(y).all()
            scores,indices=y.softmax(1).topk(5)
            f.write(json.dumps({'image':name,'ground_truth_id':t,'top5':[{'id':k,'label':model.config.id2label[k],'score':v} for k,v in zip(indices[0].tolist(),scores[0].tolist())]})+'\n')
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,model.config,p.parents[3],{'device':'cpu','purpose':'preparation check; not a GPU experiment'})
    metrics=scored['metrics'];native=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    for metric,k in [('top1_accuracy',1),('top5_accuracy',5)]:
        expected=sum(row['ground_truth_id'] in [v['id'] for v in row['top5'][:k]] for row in native)/5
        assert abs(metrics[metric]-expected)<1e-12
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    result={'state':'preparation_passed','gpu_experiment_started':False,'checkpoint_loading_strict':True,'model_classes':model.config.id2label,'full_dataset_images':5250,'cpu_images':5,'finite_logits':True,'shared_evaluator_passed':True,'scoring_matches_native':True,'training_overlap':'unknown'}
    (p/'result/preparation/checks.json').write_text(json.dumps(result,indent=2))
    (p/'weights/SHA256SUMS').write_text(''.join(f'{digest}  {n}\n' for n,(_,digest) in FILES.items()))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
