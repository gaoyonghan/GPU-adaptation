"""CPU-only preparation check, including official sequential selective scan."""
import os
os.environ['MUSA_VISIBLE_DEVICES']=''
import ast,json,hashlib,tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from einops import rearrange,repeat
from torch.utils.data import DataLoader
from timm.data import ImageNetInfo
from mambavision_runtime import MambaForImageClassification,MambaImageProcessor
from selective_scan_musa import selective_scan_fn
from imagenet_eval import ImageNetValidation
from output_format import score_run
from download_weights import FILES,verified

HERE=Path(__file__).resolve().parent
def reference_function():
 path=HERE/'upstream/selective_scan_interface_v2.2.4.py'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='c79f4432536402fe4d6c1026ccf8d5fc0aaa62b790e9a622295aee14ac45dbcc'
 tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selective_scan_ref')
 namespace={'torch':torch,'F':F,'rearrange':rearrange,'repeat':repeat}
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
 return namespace['selective_scan_ref']

def main():
 torch.set_num_threads(4);torch.manual_seed(20261205)
 ref=reference_function();scan_cases=[]
 with torch.inference_mode():
  for length in (1,7,49,196):
   for softplus in (False,True):
    for gated in (False,True):
     b,d,n=2,16,8
     args=[torch.randn(b,d,length),torch.rand(b,d,length)*0.1,-torch.exp(torch.randn(d,n)),torch.randn(b,n,length),torch.randn(b,n,length),torch.randn(d)]
     kw=dict(delta_bias=torch.rand(d)*0.1,delta_softplus=softplus,return_last_state=True,z=torch.randn(b,d,length) if gated else None)
     expected=ref(*args,**kw);actual=selective_scan_fn(*args,**kw)
     errors=[]
     for got,want in zip(actual,expected):
      torch.testing.assert_close(got,want,rtol=5e-5,atol=5e-5);errors.append(float((got-want).abs().max()))
     scan_cases.append(dict(length=length,softplus=softplus,gated=gated,max_abs_errors=errors))
 print('Official selective scan comparison passed:',len(scan_cases),'cases',flush=True)
 model_dir=HERE.parent;project=model_dir.parents[3]
 for name,(size,sha) in FILES.items():assert verified(model_dir/'weights'/name,size,sha)
 model,_=MambaForImageClassification.from_pretrained(model_dir/'weights');model.eval()
 info=ImageNetInfo()
 mismatches=[i for i,n in enumerate(info.label_descriptions()) if model.config.id2label[i]!=n]
 if mismatches:raise ValueError('Class description ordering differs from canonical ImageNet: '+str(mismatches))
 ds=ImageNetValidation(project/'dataset/imagenet-1k/val',MambaImageProcessor.from_pretrained(model_dir/'weights'),2)
 assert ds.manifest_count==50000 and ds.synsets==info.label_names()
 loader=DataLoader(ds,batch_size=2,num_workers=2,multiprocessing_context='spawn')
 pixels,targets,names=next(iter(loader))
 mixers=[m for m in model.modules() if type(m).__name__=='MambaVisionMixer']
 assert mixers
 namespace=mixers[0].forward.__globals__
 with torch.inference_mode():
  namespace['selective_scan_fn']=ref
  expected=model(pixel_values=pixels).logits
  namespace['selective_scan_fn']=selective_scan_fn
  actual=model(pixel_values=pixels).logits
  torch.testing.assert_close(actual,expected,rtol=5e-4,atol=5e-4)
  assert actual.shape==(2,1000) and actual.isfinite().all()
  assert actual.topk(5).indices.tolist()==expected.topk(5).indices.tolist()
  values,ids=actual.softmax(-1).topk(5)
 run=Path(tempfile.mkdtemp(prefix='preparation_cpu_',dir=model_dir/'result'))
 correct1=correct5=0
 with (run/'predictions.jsonl').open('w') as out:
  for name,target,indices,scores in zip(names,targets.tolist(),ids.tolist(),values.tolist()):
   correct1+=indices[0]==target;correct5+=target in indices
   out.write(json.dumps({'image':name,'ground_truth_id':target,'top5':[{'id':i,'label':model.config.id2label[i],'synset':ds.synsets[i],'score':s} for i,s in zip(indices,scores)]})+'\n')
 ds.verify_sources_unchanged()
 scored=score_run(run,ds,model.config,project,{'device':'cpu','purpose':'preparation check only; not GPU experiment'})
 assert scored['metrics']['top1_accuracy']==correct1/2 and scored['metrics']['top5_accuracy']==correct5/2
 report={'state':'passed','purpose':'CPU readiness only; exclude from S5000 experiment statistics','gpu_experiment_executed':False,'images':2,'model_parameters':sum(p.numel() for p in model.parameters()),'strict_checkpoint_load':True,'canonical_class_labels_equal':True,'mixer_count':len(mixers),'scan_reference_sha256':'c79f4432536402fe4d6c1026ccf8d5fc0aaa62b790e9a622295aee14ac45dbcc','scan_cases':scan_cases,'full_model_cpu_prefix_vs_sequential_max_abs':float((actual-expected).abs().max()),'full_model_top5_equal':True,'spawn_workers':2,'public_scorer_counts_equal':True,'manifest_images':ds.manifest_count}
 (run/'check_report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('CPU preparation passed:',run,'max logits error',report['full_model_cpu_prefix_vs_sequential_max_abs'],flush=True)
if __name__=='__main__':main()
