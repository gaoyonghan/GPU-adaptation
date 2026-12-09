from pathlib import Path
TASK_ROOT = Path(__file__).resolve().parents[5]
import os, sys, json, time, traceback, subprocess, runpy
from pathlib import Path
R=Path('/data/zhoujianjie');HERE=Path(os.environ.get('A100_TOP1_CACHE', R/'archive/runs/classification_top1_supplement_20261127'));E=R/'environment_setup';P=R/'model_inference_for_GPU_adaptation'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TMPDIR=str(HERE/'tmp'),HF_HOME=str(HERE/'cache'),HF_MODULES_CACHE=str(HERE/'cache/modules'),TORCH_HOME=str(HERE/'cache/torch'),XDG_CACHE_HOME=str(HERE/'cache'),PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
sys.path=[p for p in sys.path if p and str(Path(p).resolve())!=str(HERE)]
mid,out=sys.argv[1],Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def save(name,data):
 p=out/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(data,ensure_ascii=False,indent=2));t.replace(p)
OWN_GPU_PID=os.getpid()
def other_gpu():
 p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
 if p.returncode:raise RuntimeError('GPU query failed: '+p.stderr)
 return [int(x.strip()) for x in p.stdout.splitlines() if x.strip().isdigit() and int(x.strip())!=OWN_GPU_PID]
def check_gpu():
 others=other_gpu()
 if others:raise InterruptedError('Yield GPU: other PIDs='+repr(others)+' self='+str(os.getpid()))
try:
 check_gpu()
 # Reuse existing environment import bootstrap without modifying its files or installed packages.
 sys.path[:0]=[str(E),str(E/'native_sources/evaluation_audit')]
 old=sys.argv;sys.argv=['bootstrap','--check-imports']
 try:runpy.run_path(str(E/'run_model.py'),run_name='__main__')
 except SystemExit as ex:
  if ex.code:raise
 sys.argv=old
 sys.path.insert(0, str(Path(__file__).resolve().parent))
 import torch
 import imagenet_native_a100 as native
 import siglip_native_a100 as sig
 data=native.verify_dataset()
 labels,templates=native.protocol_text('clip_80')
 weights=TASK_ROOT / 'zhoujianjie/models'/mid.replace('/','__')/'weights'
 receipt=json.loads((weights/'download_receipt.json').read_text())
 config={'model_id':mid,'checkpoint_receipt':receipt,'dataset':data,'task':'zero_shot_image_classification','evaluation_kind':'user_authorized_engineering_baseline','official_reference':None,'official_acceptance':False,'class_names':labels,'prompt_templates':templates,'prompt_language':'en','classifier':'L2-normalize each text embedding; average 80 prompts per class; L2-normalize class vectors; cosine argmax','original_results_modified':False,'batch_size':16,'text_batch_size':128,'gpu_policy':'single primary task; yield if another GPU process appears','user_authorization':'2026-11-27: 就按照这个要求跑吧; 工程分类Top-1基线','comparability':'New engineering protocol; not a reproduction of prior retrieval metrics; English prompts may be unsuitable for monolingual encoders and are explicitly fixed, not translated.'}
 fashion=mid.startswith('Marqo/') or mid=='patrickjohncyh/fashion-clip'
 if mid=='lyua1225/clip-huge-zh-75k-steps-bs4096':
  import three_native_a100 as original
  original.b01.model_dir=lambda _:weights
  adapter=original.LyuaChineseAdapter()
  model=adapter.model
  text_encode=adapter.text_features
  def image_input(images):return adapter.processor(images=images,return_tensors='pt')['pixel_values'].cuda(non_blocking=True)
  def image_forward(inputs):
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):x=sig.pooled(model.get_image_features(pixel_values=inputs))
   return torch.nn.functional.normalize(x.float(),dim=-1)
  config['precision']='Original LyuaChineseAdapter FP16 weights and CUDA FP16 autocast'
  config['preprocessing']='Original local CLIPImageProcessor; original audited local AutoTokenizer trust_remote_code=True, padding=True, max_length=77, token_type_ids removed'
  config['tokenizer_source']='Original three_native_a100.LyuaChineseAdapter, same as successful A100 retrieval'
 elif fashion:
  import evaluate_marqo_atlas_official as common
  common.MODELS[mid]['path']=weights
  model,preprocess,tokenizer=common.load_local_model(mid)
  def text_encode(texts):
   tokens=tokenizer(texts).cuda(non_blocking=True)
   with torch.inference_mode(),torch.autocast('cuda'):
    x=model.encode_text(tokens,normalize=True)
   return x.float()
  def image_input(images):return torch.stack([preprocess(x) for x in images]).cuda(non_blocking=True)
  def image_forward(inputs):
   with torch.inference_mode(),torch.autocast('cuda'):return model.encode_image(inputs,normalize=True).float()
  config['precision']='Original fashion loader: FP16 HF weights or FP32 OpenCLIP weights, original autocast'
  config['preprocessing']='Original evaluate_marqo_atlas_official.load_local_model transform'
 else:
  from transformers import AutoModel,AutoProcessor
  navit=mid.startswith('HuggingFaceM4/')
  processor_path=TASK_ROOT / 'zhoujianjie/models/google__siglip-so400m-patch14-384/weights' if navit else weights
  processor=AutoProcessor.from_pretrained(processor_path,local_files_only=True)
  model=AutoModel.from_pretrained(weights,local_files_only=True,trust_remote_code=navit).cuda().eval()
  def text_encode(texts):
   kw={'padding':'max_length' if model.config.model_type=='siglip' else True,'truncation':True,'return_tensors':'pt'}
   if model.config.model_type=='siglip':kw['max_length']=int(model.config.text_config.max_position_embeddings)
   inp={k:v.cuda() for k,v in processor(text=texts,**kw).items()}
   with torch.inference_mode():x=sig.pooled(model.get_text_features(**inp))
   return torch.nn.functional.normalize(x.float(),dim=-1)
  def image_input(images):return {k:v.cuda() for k,v in processor(images=images,return_tensors='pt',padding=True).items()}
  def image_forward(inputs):
   with torch.inference_mode():x=sig.pooled(model.get_image_features(**inputs))
   return torch.nn.functional.normalize(x.float(),dim=-1)
  config['precision']='FP32 original native HF loading (no autocast)'
  config['preprocessing']='Exact local AutoProcessor: '+str(processor_path)
  config['processor_configuration']=processor.to_dict() if hasattr(processor,'to_dict') else str(processor)
  if navit:config['navit_note']='Original NaViT weights and prior retrieval processor; not claiming equivalence to base SigLIP or official 384px accuracy.'
 # GPU PID may be reported in the host namespace; bind only after an exclusive empty-GPU start and a real allocated CUDA model.
 visible=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
 ids=[int(x.strip()) for x in visible.stdout.splitlines() if x.strip().isdigit()]
 if len(ids)==1 and torch.cuda.memory_allocated()>0:
  OWN_GPU_PID=ids[0]
  config['gpu_pid_mapping']={'worker_pid':os.getpid(),'nvml_pid':OWN_GPU_PID,'condition':'GPU empty before load; exactly one NVML compute process after CUDA model allocation'}
 check_gpu()
 save('config.json',config)
 print('PREFLIGHT_MAPPING',mid,receipt.get('revision',receipt.get('resolved_revision')),data['repo_id'],data['split'],'reference=null; engineering only',flush=True)
 vectors=[]
 for index,label in enumerate(labels):
  check_gpu();features=text_encode([t.format(label) for t in templates]);vectors.append(torch.nn.functional.normalize(features.mean(0),dim=0))
  if index%100==0:print('TEXT_CLASSES',index,'/1000',flush=True)
 classifier=torch.stack(vectors).T.contiguous();del vectors
 n=correct=top5correct=0;forward=0.;start=time.perf_counter()
 with (out/'predictions.jsonl').open('w') as f:
  for shard,images,targets in native.parquet_batches(16):
   check_gpu();inputs=image_input(images)
   torch.cuda.synchronize();tick=time.perf_counter();features=image_forward(inputs);torch.cuda.synchronize();forward+=time.perf_counter()-tick
   scores=features@classifier;pred=scores.topk(5,dim=1).indices.cpu().tolist()
   for target,rank in zip(targets,pred):
    f.write(json.dumps({'sample_index':n,'shard':shard,'target':target,'prediction':rank[0],'top5':rank})+'\n');correct+=int(rank[0]==target);top5correct+=int(target in rank);n+=1
   if n%1024<16:
    f.flush();save('progress.json',{'status':'running','num_samples':n,'correct':correct,'forward_seconds':forward});print('IMAGES',n,'/50000',flush=True)
 assert n==50000,n
 check_gpu()
 save('metrics.json',{'status':'completed','model_id':mid,'dataset_name':'ILSVRC/imagenet-1k validation','num_samples':n,'top1_accuracy':correct/n,'top5_accuracy':top5correct/n,'forward_total_seconds':forward,'forward_ms_per_sample':forward*1000/n,'timing_scope':'CUDA synchronized image encoder forward; excludes preprocessing, transfer, prompt encoding and similarity scoring','pipeline_seconds':time.perf_counter()-start,'evaluation_kind':'engineering_baseline','official_reference':None,'official_acceptance':False,'prediction_path':str(out/'predictions.jsonl'),'config_path':str(out/'config.json')})
 print('COMPLETED',mid,correct/n,flush=True)
except BaseException as ex:
 save('error.json',{'status':'preempted' if isinstance(ex,InterruptedError) else 'failed','model_id':mid,'error':str(ex),'traceback':traceback.format_exc()});traceback.print_exc();sys.exit(75 if isinstance(ex,InterruptedError) else 1)
