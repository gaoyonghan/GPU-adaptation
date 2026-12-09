from pathlib import Path
import sys,json,torch,py_compile,hashlib
from collections import Counter
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'inference'))
from runtime_support import NativeClassifier,Processor
from scene_data import SceneTest
from output_format import score_run
from torch.utils.data import DataLoader

def main():
    torch.set_num_threads(1)
    m=NativeClassifier(p/'weights').eval();processor=Processor();ds=SceneTest(p.parents[3]/'dataset/indoor_scene',processor,m.config.id2label)
    assert ds.total_rows==1558 and len(ds.mapped_counts)==51 and len(m.config.id2label)==64
    assert all(ds.mapping[s] is not None for s in ds.source_counts)
    # Decode and preprocess every image, but run the model on only 4 CPU samples.
    chosen=[ds.samples[i] for i in [0,1,500,1000]]
    for i in range(len(ds)):
        x,t,sid=ds[i];assert x.shape==(3,224,224) and torch.isfinite(x).all()
    ds.samples=chosen;ds.sources[0]['selected_rows']=4
    r=p/'result/preparation/cpu_interface_check';r.mkdir(exist_ok=True)
    with (r/'predictions.jsonl').open('w') as f:
        for i in range(len(ds)):
            x,target,sid=ds[i]
            with torch.inference_mode():z=m(x[None]).logits
            assert z.shape==(1,64) and torch.isfinite(z).all()
            values,ids=z.softmax(1).topk(5,dim=1)
            f.write(json.dumps({'image':sid,'ground_truth_id':target,'top5':[{'id':k,'label':m.config.id2label[k],'score':v} for k,v in zip(ids[0].tolist(),values[0].tolist())]})+'\n')
    # Verify worker spawning can load Arrow and unpickle native transform classes.
    loader=DataLoader(ds,batch_size=2,num_workers=2,multiprocessing_context='spawn')
    assert sum(len(batch[1]) for batch in loader)==4
    ds.verify_sources_unchanged()
    scored=score_run(r,ds,m.config,p.parents[3],{'device':'cpu','purpose':'preparation only, not GPU experiment'})
    records=[json.loads(l) for l in (r/'predictions.jsonl').read_text().splitlines()]
    for metric,k in [('top1_accuracy',1),('top5_accuracy',5)]:
        native=sum(row['ground_truth_id'] in [v['id'] for v in row['top5'][:k]] for row in records)/4
        assert abs(scored['metrics'][metric]-native)<1e-12
    for f in [p/'inference.py',*list((p/'inference').glob('*.py'))]:py_compile.compile(str(f),doraise=True)
    result={'state':'preparation_passed','gpu_experiment_started':False,'source_rows':1558,'observed_test_classes':51,'checkpoint_classes':64,'unmapped_test_samples':0,'all_images_decode_preprocess_checked':True,'cpu_model_images':4,'spawn_loader_passed':True,'public_evaluator_passed':True,'scoring_matches_native':True,'mapping_by_source_id':ds.mapping,'source_class_names':ds.source_names,'model_class_names':m.config.id2label,'source_sha256':ds.digest}
    (p/'result/preparation/checks.json').write_text(json.dumps(result,indent=2))
    from download_weights import FILES
    (p/'weights/SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,(_,h) in FILES.items()))
    print(json.dumps({k:v for k,v in result.items() if k not in ['mapping_by_source_id','source_class_names','model_class_names']}),flush=True)

if __name__=='__main__':main()
