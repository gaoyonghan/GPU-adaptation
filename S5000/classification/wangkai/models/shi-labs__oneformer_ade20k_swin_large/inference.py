#!/usr/bin/env python3
import os,sys,json,time,tempfile,traceback,subprocess,argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch,torch_musa
from transformers import OneFormerProcessor,OneFormerForUniversalSegmentation
M=Path(__file__).resolve().parent
D=M.parents[3]/'dataset/ADE20K'
def main():
 p=argparse.ArgumentParser(description='OneFormer ADE20K semantic inference and class-region Mask AP')
 p.add_argument('--limit',type=int,default=None,help='optional smoke-test sample limit')
 a=p.parse_args()
 if a.limit is not None and a.limit<1:p.error('--limit must be >=1')
 if not torch.musa.is_available() or torch.musa.device_count()!=1:
  raise RuntimeError('Select exactly one MUSA GPU with MUSA_VISIBLE_DEVICES')
 pairs=sorted((D/'images/validation').glob('*.jpg'))
 ann=D/'annotations/validation'
 if len(pairs)!=2000 or any(not (ann/(x.stem+'.png')).exists() for x in pairs):
  raise ValueError('ADE20K validation must contain exactly 2000 paired images and masks')
 if a.limit:pairs=pairs[:a.limit]
 run=Path(tempfile.mkdtemp(prefix='smoke_' if a.limit else 'ade20k_val_',dir=M/'result'))
 (run/'masks').mkdir()
 def write(n,v):(run/n).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
 write('status.json',{'state':'starting','completed':0,'total':len(pairs)})
 try:
  processor=OneFormerProcessor.from_pretrained(M/'weights',local_files_only=True,repo_path=str(M/'weights'))
  model,info=OneFormerForUniversalSegmentation.from_pretrained(M/'weights',local_files_only=True,output_loading_info=True)
  if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise ValueError(str(info))
  model.eval().to('musa:0');forward=0.0
  for i,path in enumerate(pairs):
   with Image.open(path) as im:
    image=im.convert('RGB');size=(image.height,image.width)
    inputs=processor(images=image,task_inputs=['semantic'],return_tensors='pt').to('musa:0')
   with torch.inference_mode():
    if i==0:model(**inputs)
    torch.musa.synchronize();t=time.perf_counter();outputs=model(**inputs);torch.musa.synchronize();forward+=time.perf_counter()-t
    pred=processor.post_process_semantic_segmentation(outputs,target_sizes=[size])[0].cpu().numpy().astype(np.uint8)
   Image.fromarray(pred).save(run/'masks'/(path.stem+'.png'))
   if (i+1)%50==0 or i+1==len(pairs):
    write('status.json',{'state':'running','completed':i+1,'total':len(pairs)})
    print(f'Processed {i+1}/{len(pairs)}',flush=True)
  write('status.json',{'state':'evaluating','completed':len(pairs),'total':len(pairs)})
  subprocess.run([sys.executable,str(M/'inference/mask_ap.py'),'--run-dir',str(run)],check=True)
  ap=json.loads((run/'mask_ap.json').read_text())
  write('summary.json',{'model':'shi-labs/oneformer_ade20k_swin_large','dataset':'ADE20K validation','images':len(pairs),'mask_ap':ap['mask_ap'],'mask_ap_percent':ap['mask_ap']*100,'ap50':ap['ap50'],'ap75':ap['ap75'],'mean_forward_ms_per_image':forward*1000/len(pairs),'timing_note':'synchronized forward only; excludes warmup, transfers, postprocessing and metric calculation','gpu_visible_devices':os.getenv('MUSA_VISIBLE_DEVICES'),'evaluation_definition':ap['metric'],'score_policy':ap['score_policy']})
  write('status.json',{'state':'completed','completed':len(pairs),'total':len(pairs)})
 except BaseException as e:
  write('status.json',{'state':'failed','error_type':type(e).__name__,'error':str(e)})
  traceback.print_exc();raise
 print('RESULT_DIR',run,flush=True)
if __name__=='__main__':main()
