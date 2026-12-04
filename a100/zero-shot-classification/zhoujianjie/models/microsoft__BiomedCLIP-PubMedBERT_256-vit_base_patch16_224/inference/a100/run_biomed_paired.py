from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
import os,sys,json,time,runpy
from pathlib import Path
root=(Path(__file__).resolve().parents[4]);os.chdir(root)
# Reuse validated environment bootstrap without executing a model.
sys.argv=['bootstrap','--check-imports']
try:runpy.run_path(str(root/'environment_setup/run_model.py'),run_name='__main__')
except SystemExit as e:
 if e.code:raise
base=TASK_ROOT / 'zhoujianjie';sys.path.insert(0,str(base))
from shared.handoff_runtime import configure_legacy
from shared.standard_dataset import StandardDataset
from shared.project_paths import standard_dataset_path
b01,_=configure_legacy()
data=StandardDataset(standard_dataset_path('zero-shot-classification/zhoujianjie/dataset_indexes/pcam_test'))
print(json.dumps({'model':'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224','dataset':data.validate(),'purpose':'A100_P800_paired_baseline','official_acceptance':False}),flush=True)
import torch
from sklearn.metrics import f1_score,precision_score,recall_score,matthews_corrcoef
adapter=b01.load_adapter('microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224','OpenCLIP')
labels=['normal lymph node','lymph node metastasis']
templates=['this is an image of {}','{} presented in image']
classifier=torch.stack([torch.nn.functional.normalize(adapter.text_features([t.format(label) for t in templates]).mean(0),dim=0) for label in labels],dim=1)
from datetime import datetime
out = Path(os.environ["ZERO_SHOT_OUTPUT_ROOT"]); out.mkdir(parents=True, exist_ok=True)
targets=[];preds=[];hit5=0;start=time.perf_counter()
with (out/'predictions.jsonl').open('w') as f:
 for rows,images in data.batches(64):
  features=adapter.image_features(images);rank=(features@classifier).topk(min(5,len(data.categories)),dim=1).indices.cpu().tolist()
  for row,ids in zip(rows,rank):
   y=row['label'];targets.append(y);preds.append(ids[0]);hit5+=y in ids
   f.write(json.dumps({'sample_id':row['sample_id'],'target':y,'prediction':ids[0],'top5_predictions':ids})+'\n')
  print('PROGRESS',len(targets),data.metadata['sample_count'],flush=True)
assert len(targets)==data.metadata['sample_count']
metrics={'top1_accuracy':sum(a==b for a,b in zip(targets,preds))/len(targets),'top5_accuracy':None,'weighted_f1':f1_score(targets,preds,average='weighted'),'weighted_precision':precision_score(targets,preds,average='weighted',zero_division=0),'weighted_recall':recall_score(targets,preds,average='weighted',zero_division=0),'mcc':matthews_corrcoef(targets,preds)}
result={'model':'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224','sample_count':len(targets),'metrics':metrics,'forward_seconds':adapter.forward_seconds,'forward_ms_per_sample':adapter.forward_seconds*1000/len(targets),'pipeline_seconds':time.perf_counter()-start,'batch_size':64,'precision':'fp16','purpose':'A100_P800_paired_baseline','official_acceptance_assessed':False,'gpu':torch.cuda.get_device_name(0)}
(out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
