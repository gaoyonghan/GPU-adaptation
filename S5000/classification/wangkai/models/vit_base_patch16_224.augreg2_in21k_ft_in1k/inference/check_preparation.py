from pathlib import Path
import sys,json,torch,csv,py_compile
from collections import Counter
from native_model import NativeClassifier,Processor
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from imagenet_eval import ImageNetValidation
from output_format import score_run
from download_weights import FILES,matches

def main():
    torch.set_num_threads(1)
    for n,(size,digest) in FILES.items():assert matches(p/'weights'/n,size,digest),n
    model=NativeClassifier(p/'weights').eval()
    processor=Processor(model.data_config)
    assert tuple(model.data_config['input_size'])==(3,224,224) and model.data_config['crop_pct']==0.9
    ds=ImageNetValidation(p.parents[3]/'dataset/imagenet-1k/val',processor,2)
    assert ds.synsets==model.synsets
    with (ds.image_dir.parent/'hf_labels.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==50000 and Counter(int(x['class_id']) for x in rows)==Counter({i:50 for i in range(1000)})
    assert all((ds.image_dir/x['file_name']).is_file() for x in rows)
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as out:
        for i in range(len(ds)):
            x,target,name=ds[i];assert x.shape==(3,224,224)
            with torch.inference_mode():z=model(pixel_values=x[None]).logits
            assert z.shape==(1,1000) and torch.isfinite(z).all()
            scores,ids=z.softmax(1).topk(5,dim=1)
            out.write(json.dumps({'image':name,'ground_truth_id':target,'top5':[{'id':k,'label':model.config.id2label[k],'synset':ds.synsets[k],'score':v} for k,v in zip(ids[0].tolist(),scores[0].tolist())]})+'\n')
            print('CPU image checked',i+1,flush=True)
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,model.config,p.parents[3],{'device':'cpu','purpose':'preparation only, not GPU experiment'})
    native=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    for metric,k in [('top1_accuracy',1),('top5_accuracy',5)]:
        expected=sum(x['ground_truth_id'] in [v['id'] for v in x['top5'][:k]] for x in native)/len(native)
        assert abs(scored['metrics'][metric]-expected)<1e-12
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    result={'state':'preparation_passed','gpu_experiment_started':False,'strict_checkpoint_load':True,'model_classes':1000,'class_labels_match_reference':True,'manifest_images':50000,'images_per_class':50,'all_image_paths_exist':True,'cpu_images':2,'pixel_shape':[3,224,224],'finite_logits':True,'public_evaluator_passed':True,'scoring_matches_native':True,'manifest_sha256':ds.manifest_sha256,'synsets_sha256':ds.synsets_sha256,'processor':model.data_config}
    (p/'result/preparation/checks.json').write_text(json.dumps(result,indent=2))
    (p/'weights/SHA256SUMS').write_text(''.join(f'{digest}  {n}\n' for n,(_,digest) in FILES.items()))
    print(json.dumps({k:v for k,v in result.items() if k!='processor'}),flush=True)

if __name__=='__main__':main()
