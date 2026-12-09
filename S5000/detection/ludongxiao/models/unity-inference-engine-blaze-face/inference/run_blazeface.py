#!/usr/bin/env python3
"""Run Unity BlazeFace original ONNX weights on real images and report three metrics."""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import shlex
import sys
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'unity/inference-engine-blaze-face'
SIDE, WARMUP = 128, 20


class Tee:
    def __init__(self, stream, log):self.stream,self.log=stream,log
    def write(self,text):self.log.write(text);self.log.flush();return self.stream.write(text)
    def flush(self):self.log.flush();self.stream.flush()
    def __getattr__(self,name):return getattr(self.stream,name)


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def preprocess(path):
    """Reproduce the pinned Unity Linear/sRGB affine-sampling shader on CPU."""
    with Image.open(path) as image:rgb=np.asarray(image.convert('RGB'),dtype=np.float32)/np.float32(255)
    height,width=rgb.shape[:2]
    if min(height,width)<=0:raise ValueError('Invalid image dimensions.')
    # Unity's Linear project samples an sRGB texture in linear RGB.
    linear=np.where(rgb<=np.float32(.04045),rgb/np.float32(12.92),
                    ((rgb+np.float32(.055))/np.float32(1.055))**np.float32(2.4))
    size=max(width,height);scale=np.float32(size/SIDE)
    offset_x=np.float32((width-size)/2);offset_y=np.float32((height-size)/2)
    xc=np.arange(SIDE,dtype=np.float32)*scale+offset_x
    yc=np.arange(SIDE,dtype=np.float32)*scale+offset_y
    mask=(yc[:,None]>=0)&(yc[:,None]<=height)&(xc[None,:]>=0)&(xc[None,:]<=width)
    # Texture sampling at uv maps integer tensor coordinates to pixel centers minus .5.
    x=np.clip(xc-np.float32(.5),0,width-1);y=np.clip(yc-np.float32(.5),0,height-1)
    x0=np.floor(x).astype(np.int64);y0=np.floor(y).astype(np.int64)
    x1=np.minimum(x0+1,width-1);y1=np.minimum(y0+1,height-1)
    dx=(x-x0.astype(np.float32))[None,:,None];dy=(y-y0.astype(np.float32))[:,None,None]
    top=linear[y0[:,None],x0[None,:]]*(1-dx)+linear[y0[:,None],x1[None,:]]*dx
    bottom=linear[y1[:,None],x0[None,:]]*(1-dx)+linear[y1[:,None],x1[None,:]]*dx
    sampled=(top*(1-dy)+bottom*dy)*mask[:,:,None]
    # Keep the source shader's exact parentheses; do not replace this with another gamma formula.
    encoded=np.where(sampled>np.float32(.0031308),
                     np.float32(1.055)*(np.abs(sampled)**np.float32(1/2.4)-np.float32(.055)),
                     np.float32(12.92)*sampled)
    tensor=np.ascontiguousarray((np.float32(2)*encoded-np.float32(1))[None],dtype=np.float32)
    return tensor,{'width':width,'height':height,'scale':float(scale),
                   'offset_x':float(offset_x),'offset_y':float(offset_y)}


def postprocess(boxes,logits,anchors,transform,confidence,iou_threshold,maximum):
    if boxes.shape!=(1,896,16) or logits.shape!=(1,896,1):raise ValueError('Unexpected model output shape.')
    if not np.isfinite(boxes).all() or not np.isfinite(logits).all():raise ValueError('Nonfinite network output.')
    with np.errstate(over='ignore',under='ignore'):
        scores=np.float32(1)/(np.float32(1)+np.exp(-np.clip(logits[0,:,0],-100,100)))
    raw=boxes[0]
    candidates=np.flatnonzero((scores>=confidence)&(raw[:,2]>0)&(raw[:,3]>0))
    centers=raw[candidates,:2]+anchors[candidates,:2]*np.float32(SIDE)
    half=raw[candidates,2:4]*np.float32(.5)
    corners=np.concatenate([centers-half,centers+half],axis=1)
    order=np.argsort(-scores[candidates],kind='stable')
    keep=[]
    areas=(corners[:,2]-corners[:,0])*(corners[:,3]-corners[:,1])
    while order.size and len(keep)<maximum:
        index=int(order[0]);keep.append(index);rest=order[1:]
        if not rest.size:break
        wh=np.maximum(0,np.minimum(corners[index,2:],corners[rest,2:])-np.maximum(corners[index,:2],corners[rest,:2]))
        intersection=wh[:,0]*wh[:,1];union=areas[index]+areas[rest]-intersection
        overlaps=np.divide(intersection,union,out=np.zeros_like(intersection),where=union>0)
        order=rest[overlaps<=iou_threshold]
    result=[]
    for index in keep:
        xy=corners[index]*np.float32(transform['scale'])
        xy[[0,2]]+=np.float32(transform['offset_x']);xy[[1,3]]+=np.float32(transform['offset_y'])
        result.append({'bbox_xyxy':xy.tolist(),'score':float(scores[candidates[index]]),
                       'anchor_index':int(candidates[index])})
    return result


def save_preview(path,found,output):
    with Image.open(path) as original:image=original.convert('RGB')
    draw=ImageDraw.Draw(image)
    for detection in [d for d in found if d['score']>=.5]:
        x1,y1,x2,y2=detection['bbox_xyxy']
        draw.rectangle([x1,y1,x2,y2],outline='red',width=max(1,round(min(image.size)/300)))
        draw.text((max(0,x1),max(0,y1-12)),f"face {detection['score']:.2f}",fill='red')
    image.save(output)


def inputs(args):
    if args.source:
        source=args.source.resolve()
        if not source.is_file():raise FileNotFoundError(source)
        with Image.open(source) as image:width,height=image.size
        return [{'id':1,'file_name':source.name,'width':width,'height':height,'path':source}],None
    annotation=json.loads(args.annotations.read_text())
    if annotation['categories']!=[{'id':1,'name':'face','supercategory':'face'}] and not (
        len(annotation['categories'])==1 and annotation['categories'][0]['id']==1 and annotation['categories'][0]['name']=='face'):
        raise ValueError('Expected exactly one face category.')
    if any(int(a['id'])<=0 for a in annotation['annotations']):raise ValueError('Annotation IDs must be positive.')
    images=sorted(annotation['images'],key=lambda x:x['id'])
    if args.limit is not None:images=images[:args.limit]
    selected=[]
    root=args.images_dir.resolve()
    for image in images:
        path=(root/image['file_name']).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('Missing or unsafe image path: '+str(path))
        selected.append({**image,'path':path})
    if not selected or len({image['id'] for image in selected})!=len(selected):raise ValueError('Invalid image list.')
    return selected,annotation


def evaluate(args,output):
    import torch
    if args.device.startswith('musa'):import torch_musa
    from blazeface_runtime import load_model
    device=torch.device(args.device)
    accelerator=None if device.type=='cpu' else getattr(torch,device.type)
    if accelerator is not None and not accelerator.is_available():raise RuntimeError('Requested GPU is unavailable.')
    sync=(lambda:None) if accelerator is None else lambda:accelerator.synchronize(device)
    controls=[]
    if device.type=='musa':controls=[('mudnn',torch.backends.mudnn),('musa.matmul',torch.backends.musa.matmul)]
    elif device.type=='cuda':controls=[('cudnn',torch.backends.cudnn),('cuda.matmul',torch.backends.cuda.matmul)]
    flags={}
    for name,owner in controls:
        owner.allow_tf32=False;flags[name+'.allow_tf32']=bool(owner.allow_tf32)
        if flags[name+'.allow_tf32']:raise RuntimeError('TF32 could not be disabled.')
    torch.set_float32_matmul_precision('highest')
    selected,annotation=inputs(args)
    dataset_info=annotation.get('info',{}) if annotation else {}
    dataset_name=dataset_info.get('dataset_name',dataset_info.get('description','Single image'))
    model=load_model(args.model,device)
    anchors=np.loadtxt(args.anchors,delimiter=',',dtype=np.float32)
    if anchors.shape!=(896,4):raise ValueError('Unexpected anchor shape.')
    confidence=args.conf_thres if args.conf_thres is not None else (.5 if args.source else .001)
    print(f'模型：{MODEL_ID}\n设备：{args.device}\n数据集：{dataset_name}\n图片数：{len(selected)}',flush=True)
    manifest={'model_sha256':file_hash(args.model),'anchors_sha256':file_hash(args.anchors),
              'annotations_sha256':file_hash(args.annotations) if annotation else None,
              'images':[{'image_id':image['id'],'file_name':image['file_name'],'sha256':file_hash(image['path'])} for image in selected]}
    (output/'input_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    first,_=preprocess(selected[0]['path']);warmup=torch.from_numpy(first).to(device)
    timings=[];predictions=[];examples=[]
    with torch.no_grad():
        for _ in range(WARMUP):model(warmup)
        sync();del warmup
        for index,image in enumerate(selected):
            array,transform=preprocess(image['path'])
            if (image['width'],image['height'])!=(transform['width'],transform['height']):raise ValueError('Image dimensions differ from annotations.')
            tensor=torch.from_numpy(array).to(device)
            sync();start=time.perf_counter();raw=model(tensor);sync();seconds=time.perf_counter()-start
            timings.append({'image_id':image['id'],'file_name':image['file_name'],'forward_seconds':seconds})
            found=postprocess(raw['regressors'].detach().cpu().numpy(),raw['classificators'].detach().cpu().numpy(),
                              anchors,transform,confidence,args.iou_thres,args.max_detections)
            if annotation:
                for detection in found:
                    x1,y1,x2,y2=detection['bbox_xyxy']
                    predictions.append({'image_id':image['id'],'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],'score':detection['score']})
            if index<3:
                examples.append({'image_id':image['id'],'source':str(image['path']),'transform':transform,'detections':found})
                save_preview(image['path'],found,output/f'example_{index:02d}.jpg')
            del raw,tensor
            if index==0 or (index+1)%100==0 or index+1==len(selected):print(f'Processed {index+1}/{len(selected)} real images.',flush=True)
    count=len(timings);total=math.fsum(row['forward_seconds'] for row in timings)
    if count!=len(selected) or total<=0 or not math.isfinite(total):raise RuntimeError('Invalid actual forward measurements.')
    (output/'predictions_coco.json').write_text(json.dumps(predictions,separators=(',',':'),allow_nan=False)+'\n')
    coco=None
    if annotation:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        with (output/'evaluator.log').open('w') as log,contextlib.redirect_stdout(log):
            gt=COCO(str(args.annotations));gt.dataset.setdefault('info',{})
            if predictions:dt=gt.loadRes(str(output/'predictions_coco.json'))
            else:
                dt=COCO();dt.dataset={'images':annotation['images'],'categories':annotation['categories'],'annotations':[]};dt.createIndex()
            evaluation=COCOeval(gt,dt,'bbox');evaluation.params.imgIds=[image['id'] for image in selected]
            evaluation.params.catIds=[1];evaluation.params.maxDets=[1,10,100]
            evaluation.evaluate();evaluation.accumulate();evaluation.summarize()
        coco={'ap':float(evaluation.stats[0]),'ap50':float(evaluation.stats[1]),
              'tool':'pycocotools COCOeval bbox','iou_thresholds':evaluation.params.iouThrs.tolist(),
              'max_detections_for_ap':100}
    mode='single_image' if args.source else ('smoke_subset' if args.limit is not None else 'full_validation')
    report={'completed_at_utc':datetime.now(timezone.utc).isoformat(),'model':MODEL_ID,'mode':mode,
            'model_sha256':manifest['model_sha256'],'anchors_sha256':manifest['anchors_sha256'],
            'script_sha256':file_hash(__file__),'runtime_script_sha256':file_hash(ROOT/'blazeface_runtime.py'),
            'device':{'requested':args.device,'name':platform.processor() if accelerator is None else accelerator.get_device_name(device)},
            'software':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
                        'onnx':metadata.version('onnx'),'onnxruntime':metadata.version('onnxruntime'),
                        'pillow':metadata.version('Pillow'),'pycocotools':metadata.version('pycocotools'),
                        'torch_musa':metadata.version('torch_musa') if device.type=='musa' else None},
            'math_settings':{'dtype':'float32','after':flags},
            'dataset':{'name':dataset_name,'images':len(selected),'annotation_info':dataset_info,
                       'annotations_sha256':manifest['annotations_sha256'],'metric_status':'measured' if annotation else 'not_applicable'},
            'parameters':{'command':shlex.join(sys.argv),'input_shape':[1,128,128,3],'batch_size':1,
                          'preprocessing':'Pinned Unity Linear/sRGB affine shader; max-side centered square, FP32 bilinear, source gamma parentheses retained; 2*x-1',
                          'confidence_threshold':confidence,'iou_threshold':args.iou_thres,'max_detections':args.max_detections,
                          'score':'sigmoid(clamp(raw logit,-100,100))','preview_threshold':.5,
                          'invalid_gt_policy':dataset_info.get('invalid_policy','No evaluation ground truth')},
            'timing':{'total_forward_seconds':total,'actual_timed_images':count,'average_forward_ms_per_image':total/count*1000,
                      'warmup_iterations':WARMUP,'synchronize_before_and_after_forward':accelerator is not None,
                      'formula':'total_forward_seconds / actual_timed_images * 1000',
                      'scope':'Original ONNX neural graph executed with PyTorch tensors; excludes image IO, preprocessing, device transfer, anchor/score decoding, NMS, evaluation and saving'},
            'coco_metrics':coco,'input_manifest':{'path':str(output/'input_manifest.json'),'sha256':file_hash(output/'input_manifest.json'),'images':count},
            'notes':['Original pinned Unity ONNX weights and graph, executed by PyTorch/MUSA; Unity native runtime is not used.',
                     dataset_info.get('metric_policy','No evaluation ground truth'),
                     'Subset/single-image results cannot be reported as full-validation accuracy.']}
    with (output/'forward_timings.csv').open('w',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=['image_id','file_name','forward_seconds']);writer.writeheader();writer.writerows(timings)
    (output/'examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    (output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    summary=f'模型：{MODEL_ID}\n运行模式：{mode}\n设备：{args.device}\n数据集：{dataset_name}\n'
    if coco:summary+=f"AP（IoU 0.50:0.95）：{coco['ap']:.6%}\nAP50：{coco['ap50']:.6%}\n"
    summary+=(f'实际计时图片数：{count}\n模型前向总耗时：{total:.9f} 秒\n'
              f'平均前向推理耗时：{total/count*1000:.6f} ms/图\n结果目录：{output}\n')
    if mode!='full_validation':summary+='这是单图或子集检查，不能作为全量评测结果。\n'
    (output/'summary.txt').write_text(summary,encoding='utf-8');print('\n'+summary,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['musa:0','cuda:0','cpu'],default='musa:0')
    parser.add_argument('--model',type=Path,default=ROOT/'model/blaze_face_short_range.onnx')
    parser.add_argument('--anchors',type=Path,default=ROOT/'model/anchors.csv')
    parser.add_argument('--images-dir',type=Path,default=ROOT/'data/coco2017_val/images')
    parser.add_argument('--annotations',type=Path,default=ROOT/'data/coco2017_val/annotations.json')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--conf-thres',type=float)
    parser.add_argument('--iou-thres',type=float,default=.3)
    parser.add_argument('--max-detections',type=int,default=100)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.limit is not None and args.limit<=0:parser.error('--limit must be positive')
    if args.source and args.limit is not None:parser.error('--source and --limit cannot be combined')
    if args.max_detections<=0 or not 0<=args.iou_thres<=1 or args.conf_thres is not None and not 0<=args.conf_thres<=1:parser.error('Invalid thresholds')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output=(args.output or ROOT/'results'/f'blazeface_{args.device.replace(":","_")}_{stamp}').resolve()
    output.mkdir(parents=True,exist_ok=False)
    stdout,stderr=sys.stdout,sys.stderr
    with (output/'run.log').open('w',encoding='utf-8') as log:
        sys.stdout,sys.stderr=Tee(stdout,log),Tee(stderr,log)
        try:evaluate(args,output)
        except KeyboardInterrupt:return 130
        except Exception:traceback.print_exc();return 1
        finally:sys.stdout,sys.stderr=stdout,stderr
    return 0


if __name__=='__main__':raise SystemExit(main())
