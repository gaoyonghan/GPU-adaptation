#!/usr/bin/env python3
"""BiRefNet ONNX-to-MUSA inference and class-region COCO Mask AP on DIS5K."""
import argparse,contextlib,hashlib,io,json,os,sys,tempfile,time,traceback
from pathlib import Path
MODEL=Path(__file__).resolve().parent; sys.path.insert(0,str(MODEL/'inference/vendor'))
import numpy as np
from PIL import Image
import torch,torch_musa,onnx
from onnx2torch import convert
from onnx2torch.node_converters.registry import add_converter
from onnx2torch.utils.common import OperationConverterResult,OnnxMapping
from onnx2torch.node_converters.gather import OnnxGatherND
def gather_nd(data,indices,batch_dims):
 if batch_dims==0:
  return data[tuple(indices[...,i].long() for i in range(indices.shape[-1]))]
 prefix=indices.shape[:-1]; grids=[]
 for j in range(batch_dims):
  shape=[1]*len(prefix);shape[j]=prefix[j]
  grids.append(torch.arange(prefix[j],device=indices.device).reshape(shape).expand(prefix))
 return data[tuple(grids)+tuple(indices[...,i].long() for i in range(indices.shape[-1]))]
OnnxGatherND._gather_nd=staticmethod(gather_nd)

torch.backends.mudnn.allow_tf32=False
torch.backends.musa.matmul.allow_tf32=False
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

class MultiHeadAttention(torch.nn.Module):
 def __init__(self,heads): super().__init__(); self.heads=heads
 def forward(self,q,k,v,bias):
  b,l,c=q.shape; h=self.heads; d=c//h
  q=q.reshape(b,l,h,d).transpose(1,2); k=k.reshape(b,k.shape[1],h,d).transpose(1,2); v=v.reshape(b,v.shape[1],h,-1).transpose(1,2)
  weights=torch.softmax(torch.matmul(q.float(),k.float().transpose(-1,-2))*(d**-0.5)+bias.float(),dim=-1); return torch.matmul(weights,v.float()).to(v.dtype).transpose(1,2).contiguous().reshape(b,l,-1)
@add_converter(operation_type='MultiHeadAttention',version=1,domain='com_microsoft')
def adapt_attention(node,graph): return OperationConverterResult(MultiHeadAttention(node.attributes['num_heads']),OnnxMapping(tuple(x for x in node.input_values if x),node.output_values))
def encode(mask):
 r=mu.encode(np.asfortranarray(mask.astype(np.uint8))); r['counts']=r['counts'].decode('ascii'); return r
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='musa:0');p.add_argument('--limit',type=int);a=p.parse_args()
 if a.limit is not None and a.limit<1:p.error('limit must be positive')
 if a.device!='musa:0' or not torch.musa.is_available() or torch.musa.device_count()!=1:raise RuntimeError('Select exactly one MUSA GPU')
 dataset=MODEL.parents[3]/'dataset/DIS5K'; rows=sorted((json.loads(x) for x in (dataset/'evaluation_samples.jsonl').read_text().splitlines() if x.strip() and json.loads(x)['split']=='DIS-VD'),key=lambda x:x['sample_id'])
 if len(rows)!=470:raise ValueError('Expected 470 DIS-VD samples')
 if a.limit:rows=rows[:a.limit]
 (MODEL/'result').mkdir(exist_ok=True);run=Path(tempfile.mkdtemp(prefix='smoke_' if a.limit else 'disvd_',dir=MODEL/'result'));(run/'masks').mkdir()
 def write(name,obj): (run/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
 write('status.json',{'state':'running','completed':0})
 try:
  path=MODEL/'weights/onnx/model.onnx'; digest=hashlib.sha256(path.read_bytes()).hexdigest()
  write('run_record.json',{'model':'onnx-community/BiRefNet_lite-ONNX','revision':'de15b22ba131738a16dff04aab8bdf8dc32e3ac1','weights_sha256':digest,'gpu':os.getenv('MUSA_VISIBLE_DEVICES'),'input':'float32 input and FP32 checkpoint','adaptation':'onnx2torch with MUSA GatherND, Split and integer contiguous fixes','dataset':'DIS5K DIS-VD','samples':len(rows),'threshold':0.5})
  graph=onnx.load(str(path))
  for node in graph.graph.node:
   if node.domain=='com.microsoft':node.domain='com_microsoft'
  for op in graph.opset_import:
   if op.domain=='com.microsoft':op.domain='com_microsoft'
  model=convert(graph); [(setattr(z,'normalized_shape',tuple(z.weight.shape))) for z in model.modules() if isinstance(z,torch.nn.LayerNorm) and 0 in z.normalized_shape and z.weight is not None]; model.eval().to(a.device);del graph
  gt={'info':{'description':'binary class-region mask AP'},'images':[],'categories':[{'id':1,'name':'foreground'}],'annotations':[]}; preds=[];forward=0.;start=time.perf_counter()
  for i,row in enumerate(rows):
   assets={x['role']:dataset/x['path'] for x in row['assets']}
   with Image.open(assets['image']) as im:
    image=im.convert('RGB'); size=image.size;x=np.asarray(image.resize((1024,1024),Image.Resampling.BILINEAR),np.float32)/255
   x=((x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)[None].copy(); x=torch.from_numpy(x).to(a.device)
   with torch.inference_mode():
    if i==0:model(x)
    torch.musa.synchronize();t=time.perf_counter();out=model(x);torch.musa.synchronize();forward+=time.perf_counter()-t;prob=out.float().sigmoid().cpu().numpy().squeeze()
   pred=np.asarray(Image.fromarray((np.clip(prob,0,1)*255).astype(np.uint8)).resize(size,Image.Resampling.BILINEAR))>=128
   gtpath=assets.get('ground_truth',assets.get('mask'))
   with Image.open(gtpath) as im: raw=np.asarray(im.convert('L'))
   actual=raw>127
   if actual.shape!=pred.shape: raise ValueError('mask dimensions differ '+row['sample_id'])
   imgid=i+1;h,w=actual.shape; gt['images'].append({'id':imgid,'width':w,'height':h}); filename=f'{imgid:04d}.png';Image.fromarray(pred.astype(np.uint8)*255).save(run/'masks'/filename)
   if actual.any():
    e=encode(actual);gt['annotations'].append({'id':len(gt['annotations'])+1,'image_id':imgid,'category_id':1,'segmentation':e,'area':int(actual.sum()),'bbox':mu.toBbox(e).tolist(),'iscrowd':0})
   if pred.any():preds.append({'image_id':imgid,'category_id':1,'segmentation':encode(pred),'score':1.0})
   if imgid%25==0 or imgid==len(rows):print(f'Processed {imgid}/{len(rows)}',flush=True);write('status.json',{'state':'running','completed':imgid})
  with contextlib.redirect_stdout(io.StringIO()):
   c=COCO();c.dataset=gt;c.createIndex();d=c.loadRes(preds);e=COCOeval(c,d,'segm');e.params.imgIds=[x['id'] for x in gt['images']];e.evaluate();e.accumulate();e.summarize()
  result={'metric':'derived_class_region_mask_ap','dataset':'DIS5K DIS-VD','sample_count':len(rows),'mask_ap':float(e.stats[0]),'ap50':float(e.stats[1]),'ap75':float(e.stats[2]),'score_policy':'constant 1.0','sort':'lexicographic sample_id','mean_forward_ms_per_image':forward*1000/len(rows),'forward_seconds':forward,'elapsed_seconds':time.perf_counter()-start,'adaptation':'ONNX graph converted to PyTorch MUSA; A100 runtime unverified','note':'class-region proxy; GPU forward time excludes preprocessing, input transfer and output transfer'}
  write('summary.json',result);write('status.json',{'state':'completed','completed':len(rows)});print(json.dumps(result,indent=2),flush=True)
 except BaseException as exc:
  write('status.json',{'state':'failed','error':str(exc)});traceback.print_exc();raise
if __name__=='__main__':main()


