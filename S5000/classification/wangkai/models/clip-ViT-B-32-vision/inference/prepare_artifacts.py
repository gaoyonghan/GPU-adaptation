"""Rebuild exact visual weights, verify ONNX equivalence, and cache class text features on CPU."""
import os
os.environ['MUSA_VISIBLE_DEVICES'] = ''
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'runtime'))
import numpy as np
import torch
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection,CLIPModel,CLIPTokenizer,CLIPImageProcessor
from safetensors.torch import save_file
from PIL import Image
torch.set_num_threads(2)
W=HERE.parent/'weights'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()

def main():
 assert digest(W/'model.onnx')=='c68d3d9a200ddd2a8c8a5510b576d4c94d1ae383bf8b36dd8c084f94e1fb4d63'
 graph=onnx.load(str(W/'model.onnx'))
 arrays={x.name:numpy_helper.to_array(x).copy() for x in graph.graph.initializer}
 cfg=CLIPVisionConfig.from_pretrained(str(W),local_files_only=True);cfg._attn_implementation='eager'
 model=CLIPVisionModelWithProjection(cfg).eval()
 state={k:torch.from_numpy(v.copy()) for k,v in arrays.items() if k in model.state_dict()}
 used=set(state)
 for node in graph.graph.node:
  if node.op_type=='MatMul' and node.input[1] in arrays:
   key=node.name.strip('/').removesuffix('/MatMul').replace('/','.')+'.weight'
   if key not in model.state_dict():raise ValueError(key)
   state[key]=torch.from_numpy(arrays[node.input[1]].T.copy());used.add(node.input[1])
 if used!=set(arrays):raise ValueError('Unmapped ONNX parameters: '+str(set(arrays)-used))
 model.load_state_dict(state,strict=True)
 save_file({k:v.contiguous() for k,v in state.items()},str(W/'vision_from_onnx.safetensors'))
 del graph,arrays,state
 opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
 session=ort.InferenceSession(str(W/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
 project=HERE.parent.parents[3]
 data=project/'dataset/imagenet-1k'
 import csv
 rows=list(csv.DictReader((data/'hf_labels.csv').open()))
 proc=CLIPImageProcessor.from_pretrained(str(W),local_files_only=True)
 tests=[]
 torch.manual_seed(47)
 cases=[('random',torch.randn(2,3,224,224))]
 for row in rows[:3]:
  with Image.open(data/'val'/row['file_name']) as im:
   cases.append((row['file_name'],proc(images=im.convert('RGB'),return_tensors='pt')['pixel_values']))
 for name,x in cases:
  reference=session.run(['image_embeds'],{'pixel_values':x.numpy()})[0]
  with torch.inference_mode():out=torch.nn.functional.normalize(model(pixel_values=x).image_embeds,dim=-1).numpy()
  error=float(np.max(np.abs(reference-out)))
  np.testing.assert_allclose(out,reference,rtol=2e-4,atol=2e-5)
  tests.append({'input':name,'batch':len(x),'max_abs_error':error})
 del session,model
 print('ONNX equivalence passed',tests,flush=True)
 # Companion is the repository linked by Qdrant. Check its visual weights match ONNX.
 companion=CLIPModel.from_pretrained(str(W/'text_encoder'),local_files_only=True,attn_implementation='eager').eval()
 from safetensors.torch import load_file
 original=load_file(str(W/'vision_from_onnx.safetensors'))
 for k,v in original.items():
  if not torch.equal(companion.state_dict()[k],v):raise ValueError('Companion visual mismatch: '+k)
 print('All companion visual parameters match Qdrant exactly',flush=True)
 import timm
 from timm.data import ImageNetInfo
 info=ImageNetInfo();synsets=info.label_names();names=[n.split(',')[0] for n in info.label_descriptions()]
 assert synsets==(data/'imagenet1k_synsets.txt').read_text().splitlines()
 # Single explicit fixed template; no label fitting or prompt tuning on validation data.
 names=[n.replace('_',' ') for n in names]
 prompts=['a photo of a '+n+'.' for n in names]
 tokenizer=CLIPTokenizer.from_pretrained(str(W/'text_encoder'),local_files_only=True)
 features=[]
 with torch.inference_mode():
  for start in range(0,1000,32):
   batch=tokenizer(prompts[start:start+32],padding=True,return_tensors='pt',truncation=True)
   v=companion.get_text_features(**batch)
   features.append(torch.nn.functional.normalize(v,dim=-1))
   if start%256==0:print('Text features',start,flush=True)
 features=torch.cat(features)
 assert features.shape==(1000,512) and torch.isfinite(features).all()
 save_file({'text_features':features.contiguous()},str(W/'imagenet_text_features.safetensors'))
 protocol={'task':'ImageNet-1K zero-shot classification','visual_source':'Qdrant/clip-ViT-B-32-vision','visual_revision':'e0c24ed0fa57fa3e4f97f30de74c51d944036ace','text_source':'sentence-transformers/clip-ViT-B-32','text_revision':'327ab6726d33c0e22f920c83f2ff9e4bd38ca37f','template':'a photo of a {class_name}.','class_names':names,'synsets':synsets,'prompts':prompts,'normalization':'L2 image and text; logits=100*cosine','text_preparation_device':'cpu','visual_parameter_identity':'all companion visual tensors exactly equal ONNX tensors','onnx_equivalence':tests,'preprocessing':proc.to_dict(),'timing':'GPU vision + image normalization + similarity matrix; excludes cached CPU text feature preparation'}
 (W/'zeroshot_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 manifest={str(p.relative_to(W)):{'size':p.stat().st_size,'sha256':digest(p)} for p in W.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','ticket.json']}
 (W/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 (HERE.parent/'result/preparation_check.json').write_text(json.dumps({'state':'cpu_checks_passed','onnx_equivalence':tests,'companion_visual_parameters_exact_match':True,'text_features_shape':list(features.shape),'gpu_experiment_executed':False},indent=2)+'\n')
 print('Preparation complete',flush=True)
if __name__=='__main__':main()
