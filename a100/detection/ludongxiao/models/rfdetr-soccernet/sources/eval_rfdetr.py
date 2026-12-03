#!/usr/bin/env python3
"""COCO AP/AP50 and synchronized per-real-image forward timing on SoccerNet test."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image,ImageDraw
import torch
from torch.utils.data import Dataset,DataLoader
from rfdetr_runtime import ROOT,CLASSES,configure_device,load_model,network_imports,sync,sha256,postprocess

class EvaluationImages(Dataset):
    def __init__(self,root,images,size):
        self.root=root; self.images=images; self.size=size; self.transforms=None
    def __len__(self): return len(self.images)
    def __getitem__(self,index):
        if self.transforms is None:
            network_imports()
            from rfdetr.datasets.coco import make_coco_transforms_square_div_64
            self.transforms=make_coco_transforms_square_div_64('val',self.size)
        item=self.images[index]
        data=(self.root/item['file_name']).read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            image=image.convert('RGB')
            assert image.size==(item['width'],item['height'])
            tensor,_=self.transforms(image,None)
        return tensor,item,hashlib.sha256(data).hexdigest()

def collate(batch):
    assert len(batch)==1
    return batch[0]

def init_worker(_):
    torch.set_num_threads(1)

def recompute_coco(annotation,predictions,image_ids,output):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ground=COCO(str(annotation))
    detections=ground.loadRes(str(predictions))
    evaluator=COCOeval(ground,detections,'bbox')
    evaluator.params.imgIds=image_ids
    evaluator.params.catIds=list(range(4))
    evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
    precision=evaluator.eval['precision']
    per_class={}
    for index,name in enumerate(CLASSES):
        ap=precision[:,:,index,0,-1]; ap50=precision[0,:,index,0,-1]
        per_class[name]={'AP':float(ap[ap>-1].mean()),'AP50':float(ap50[ap50>-1].mean())}
    np.savez_compressed(output/'coco_precision_recall.npz',precision=precision,recall=evaluator.eval['recall'],scores=evaluator.eval['scores'])
    return {'AP':float(evaluator.stats[0]),'AP50':float(evaluator.stats[1]),'AP75':float(evaluator.stats[2]),
            'coco_stats':evaluator.stats.tolist(),'per_class':per_class,
            'iou_thresholds':evaluator.params.iouThrs.tolist(),'max_dets':evaluator.params.maxDets}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'data/soccernet_test')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',default='musa:0')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--warmup',type=int,default=20)
    parser.add_argument('--size',type=int,default=560)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--allow-unverified-subset',action='store_true',help='Only for preflight with a partial input staging area.')
    args=parser.parse_args()
    assert args.limit>=0 and args.warmup>=0 and args.workers>=0 and args.size>0 and args.size%56==0
    output=args.output or ROOT/'results'/('coco_test_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    output.mkdir(parents=True,exist_ok=False)
    annotation=args.dataset/'annotations.json'
    dataset_provenance=json.loads((args.dataset/'provenance.json').read_text())
    assert sha256(annotation)==dataset_provenance['annotation_sha256']
    if not args.allow_unverified_subset:
        assert dataset_provenance['archive_digest_verified'] is True
    data=json.loads(annotation.read_text())
    assert data['categories']==[{'id':i,'name':n} for i,n in enumerate(CLASSES)]
    images=sorted(data['images'],key=lambda x:x['id'])
    assert len({x['id'] for x in images})==len(images)==36750
    if args.limit: images=images[:args.limit]
    assert images
    device=configure_device(args.device)
    model,config,model_provenance=load_model(device)
    source_hashes={name:sha256(ROOT/name) for name in ['eval_rfdetr.py','rfdetr_runtime.py']}
    dataset=EvaluationImages(args.dataset,images,args.size)
    loader=DataLoader(dataset,batch_size=1,num_workers=args.workers,collate_fn=collate,worker_init_fn=init_worker,
                      multiprocessing_context='spawn' if args.workers else None)
    elapsed_total=0.0; prediction_count=0; input_manifest=[]; warmed=False
    progress_path=output/'progress.json'
    began=time.perf_counter()
    print('OUTPUT',output,'IMAGES',len(images),'DEVICE',device,'PHYSICAL',os.environ.get('MUSA_VISIBLE_DEVICES'),flush=True)
    with (output/'forward_timings.csv').open('w',newline='') as timing_file,(output/'predictions_coco.json').open('w') as prediction_file:
        writer=csv.DictWriter(timing_file,fieldnames=['image_id','file_name','forward_seconds'])
        writer.writeheader(); prediction_file.write('[\n'); first_prediction=True
        with torch.inference_mode():
            for index,(tensor,item,digest) in enumerate(loader):
                tensor=tensor.unsqueeze(0).to(device)
                if not warmed:
                    for _ in range(args.warmup): model(tensor)
                    sync(device); warmed=True
                sync(device); tick=time.perf_counter(); raw=model(tensor); sync(device)
                elapsed=time.perf_counter()-tick
                elapsed_total+=elapsed
                writer.writerow({'image_id':item['id'],'file_name':item['file_name'],'forward_seconds':elapsed})
                for key in ['pred_logits','pred_boxes']:
                    assert raw[key].device==device and raw[key].dtype==torch.float32 and torch.isfinite(raw[key]).all().item()
                result=postprocess(raw,item['height'],item['width'],0.0)
                assert len(result['scores'])==300
                predictions=[]
                for box,score,label in zip(result['boxes'].tolist(),result['scores'].tolist(),result['labels'].tolist()):
                    x1,y1,x2,y2=box
                    predictions.append({'image_id':item['id'],'category_id':label,'bbox':[x1,y1,x2-x1,y2-y1],'score':score})
                for prediction in predictions:
                    if not first_prediction: prediction_file.write(',\n')
                    prediction_file.write(json.dumps(prediction,separators=(',',':')))
                    first_prediction=False
                prediction_count+=len(predictions)
                input_manifest.append({'image_id':item['id'],'file_name':item['file_name'],'sha256':digest})
                if index==0:
                    from safetensors.torch import save_file
                    save_file({'input':tensor.cpu().contiguous(),'pred_logits':raw['pred_logits'].cpu().contiguous(),
                               'pred_boxes':raw['pred_boxes'].cpu().contiguous()},str(output/'first_raw.safetensors'))
                if index<3:
                    with Image.open(args.dataset/item['file_name']) as image:
                        image=image.convert('RGB'); draw=ImageDraw.Draw(image)
                        for box,score,label in zip(result['boxes'].tolist(),result['scores'].tolist(),result['labels'].tolist()):
                            if score<0.5: continue
                            draw.rectangle(box,outline=['red','lime','yellow','cyan'][label],width=2)
                            draw.text((max(box[0],0),max(box[1]-12,0)),f'{CLASSES[label]} {score:.2f}',fill='white')
                        image.save(output/f'example_{index:02d}.jpg')
                if (index+1)%100==0 or index+1==len(images):
                    timing_file.flush(); prediction_file.flush()
                    progress={'stage':'inference','processed':index+1,'total':len(images),'forward_seconds':elapsed_total,
                              'forward_ms_mean':elapsed_total/(index+1)*1000,'wall_seconds':time.perf_counter()-began}
                    progress_path.write_text(json.dumps(progress,indent=2))
                    if (index+1)%500==0 or index+1==len(images): print(json.dumps(progress),flush=True)
        prediction_file.write('\n]\n')
    assert len(input_manifest)==len(images)
    (output/'input_manifest.json').write_text(json.dumps(input_manifest,separators=(',',':'))+'\n')
    progress['stage']='coco_evaluation'; progress_path.write_text(json.dumps(progress,indent=2))
    accuracy=recompute_coco(annotation,output/'predictions_coco.json',[x['id'] for x in images],output)
    metrics={'model':'julianzu9612/RFDETR-Soccernet','revision':model_provenance['revision'],
             'model_sha256':model_provenance['delivery_checkpoint_sha256'],'device':str(device),
             'device_name':torch.musa.get_device_name(device) if device.type=='musa' else 'CPU',
             'musa_visible_devices':os.environ.get('MUSA_VISIBLE_DEVICES'),'torch_version':torch.__version__,
             'dataset':'SoccerNet/SN-Tracking-2023','dataset_revision':dataset_provenance['revision'],'split':'test',
             'full_split':not bool(args.limit),'actual_images':len(images),'total_split_images':36750,
             'annotation_sha256':sha256(annotation),'dtype':'float32','batch_size':1,'tf32':False,
             'input_size':[args.size,args.size],'warmup_excluded':args.warmup,
             'preprocessing':'Original RF-DETR1.2.1 validation: PIL bilinear SquareResize -> ToTensor /255 -> ImageNet Normalize',
             'postprocessing':'Original PostProcess sigmoid top300, all scores retained, no NMS',
             'forward_seconds_total':elapsed_total,'forward_ms_mean':elapsed_total/len(images)*1000,
             'timing_formula':'sum(each synchronized real-image model forward seconds) / actual timed images * 1000',
             'timing_excludes':['IO','preprocessing','device transfer','postprocess','COCO evaluation','saving'],
             'prediction_count':prediction_count,'accuracy':accuracy,'source_sha256':source_hashes,
             'completed_utc':datetime.now(timezone.utc).isoformat(),'end_to_end_seconds':time.perf_counter()-began}
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    report=(f'模型：julianzu9612/RFDETR-Soccernet\n数据集：SoccerNet官方test，{len(images)} / 36750张\n'
            f'设备：{metrics["device_name"]}；MUSA_VISIBLE_DEVICES={metrics["musa_visible_devices"]}\n'
            f'AP（IoU0.50:0.95）：{accuracy["AP"]*100:.6f}%\nAP50：{accuracy["AP50"]*100:.6f}%\n'
            f'平均前向推理耗时：{elapsed_total:.9f} / {len(images)} × 1000 = {metrics["forward_ms_mean"]:.6f} ms/图\n'
            f'结果目录：{output}\n')
    (output/'summary.txt').write_text(report,encoding='utf-8'); print(report,flush=True)
    progress.update({'stage':'complete','accuracy':accuracy,'metrics':'metrics.json'}); progress_path.write_text(json.dumps(progress,indent=2))

if __name__=='__main__': main()
