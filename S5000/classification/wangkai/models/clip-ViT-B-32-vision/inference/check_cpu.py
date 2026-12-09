"""Readiness verification only; not an S5000 accuracy/performance experiment."""
import os
os.environ['MUSA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,tempfile
import torch
from torch.utils.data import DataLoader
from artifacts import verify_artifacts
from native_model import NativeClassifier,Processor
from imagenet_eval import ImageNetValidation
from output_format import score_run

def main():
 torch.set_num_threads(2)
 model_dir=Path(__file__).resolve().parent.parent
 project=model_dir.parents[3]
 verify_artifacts(model_dir/'weights')
 model=NativeClassifier(model_dir/'weights').eval()
 ds=ImageNetValidation(project/'dataset/imagenet-1k/val',Processor(model_dir/'weights'),4)
 assert ds.manifest_count==50000 and ds.synsets==model.synsets
 run=Path(tempfile.mkdtemp(prefix='preparation_cpu_',dir=model_dir/'result'))
 loader=DataLoader(ds,batch_size=2,num_workers=2,multiprocessing_context='spawn')
 correct1=correct5=0
 with torch.inference_mode(),(run/'predictions.jsonl').open('w') as out:
  for pixels,targets,names in loader:
   logits=model(pixel_values=pixels).logits
   assert logits.shape==(len(names),1000) and logits.isfinite().all()
   values,ids=logits.softmax(-1).topk(5,dim=-1)
   for name,target,indices,scores in zip(names,targets.tolist(),ids.tolist(),values.tolist()):
    correct1+=indices[0]==target;correct5+=target in indices
    out.write(json.dumps({'image':name,'ground_truth_id':target,'top5':[{'id':i,'label':model.config.id2label[i],'synset':ds.synsets[i],'score':s} for i,s in zip(indices,scores)]})+'\n')
 ds.verify_sources_unchanged()
 scored=score_run(run,ds,model.config,project,{'device':'cpu','purpose':'preparation check only; not GPU experiment','evaluation_protocol':'zero-shot single template'})
 assert scored['metrics']['top1_accuracy']==correct1/4
 assert scored['metrics']['top5_accuracy']==correct5/4
 protocol=model.data_config
 # Check classification ranks as well as feature agreement against the unmodified ONNX graph.
 import sys
 sys.path.insert(0,str(model_dir/'inference/runtime'))
 import onnxruntime as ort,numpy as np
 opts=ort.SessionOptions();opts.intra_op_num_threads=2
 sess=ort.InferenceSession(str(model_dir/'weights/model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
 pixels=ds[0][0][None]
 v=sess.run(['image_embeds'],{'pixel_values':pixels.numpy()})[0]
 reference=torch.from_numpy(v)@model.text_features.T*100
 with torch.inference_mode():actual=model(pixel_values=pixels).logits
 np.testing.assert_allclose(actual.numpy(),reference.numpy(),rtol=2e-4,atol=2e-4)
 assert actual.topk(5).indices.tolist()==reference.topk(5).indices.tolist()
 report={'state':'passed','purpose':'CPU readiness only; exclude from S5000 experiment statistics','gpu_experiment_executed':False,'images':4,'logits_shape':[4,1000],'spawn_workers':2,'original_onnx_top5_equal':True,'public_scorer_counts_equal':True,'imagenet_manifest_rows':ds.manifest_count,'protocol':'zero-shot classification, a photo of a {class_name}.','cpu_check_output':str(run)}
 (run/'check_report.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
