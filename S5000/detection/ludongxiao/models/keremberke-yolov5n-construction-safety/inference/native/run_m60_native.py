"""M60: unmodified model-card yolov5 7.0.6 validator on original valid57."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import math
import os
import shutil
from pathlib import Path
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1]
WEIGHT = MODEL / "weights/keremberke/yolov5n-construction-safety/best.pt"


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def runtime(root):
    # Runtime packages are installed in the activated environment.
    os.environ['YOLOV5_CONFIG_DIR']=str(root/'config')
    (root / "config").mkdir()
    shutil.copyfile(MODEL / "resources/runtime/assets/fonts/Arial.ttf", root / "config/Arial.ttf")
    os.environ['MPLCONFIGDIR']=str(root/'matplotlib')
    os.environ['YOLOv5_AUTOINSTALL']='false'
    from npu_runtime import configure_yolov5
    assert version("yolov5") == "7.0.6"
    return configure_yolov5()


def prepare(root, archive, limit):
    from PIL import Image
    import numpy as np
    assert sha(archive)=='7332feb6f5abd953e579d71f5b450b1cde4976d0aa8eb5982cc2ca0db45a7935'
    assert sha(WEIGHT)=='3ce9a9eaf22c56759786ff7a52952d0d09c38877a53ce3eb016db2b2baceb989'
    with zipfile.ZipFile(archive) as z:
        annotation=json.loads(z.read('_annotations.coco.json'))
        assert len(annotation['images'])==57 and len(annotation['annotations'])==221
        assert [c['id'] for c in annotation['categories']]==list(range(17))
        by_image=defaultdict(list)
        for a in annotation['annotations']:
            assert not a.get('iscrowd',0) and not a.get('ignore',0)
            by_image[a['image_id']].append(a)
        manifest=[]
        for info in sorted(annotation['images'],key=lambda i:i['id'])[:limit or None]:
            target=root/'dataset/images/valid'/f'{info["id"]}.jpg'
            target.parent.mkdir(parents=True,exist_ok=True)
            data=z.read(info['file_name'])
            if target.exists(): assert target.read_bytes()==data
            else: target.write_bytes(data)
            with Image.open(target) as im:
                assert im.format=='JPEG' and im.size==(info['width'],info['height']) and im.getexif().get(274,1)==1
                im.verify()
            W,H=info['width'],info['height']; lines=[]
            for a in by_image[info['id']]:
                x,y,w,h=map(float,a['bbox'])
                assert all(math.isfinite(v) for v in [x,y,w,h]) and w>0 and h>0
                coords=[(x+w/2)/W,(y+h/2)/H,w/W,h/H]
                assert all(0<=v<=1 for v in coords), a
                line=str(a['category_id'])+' '+' '.join(f'{v:.12g}' for v in coords)
                cx,cy,nw,nh=map(float,line.split()[1:])
                assert max(abs(v-u) for v,u in zip([(cx-nw/2)*W,(cy-nh/2)*H,nw*W,nh*H],[x,y,w,h]))<1e-5
                lines.append(line)
            label=root/'dataset/labels/valid'/f'{info["id"]}.txt';label.parent.mkdir(parents=True,exist_ok=True)
            text='\n'.join(lines)+('\n' if lines else '')
            if label.exists(): assert label.read_text()==text
            else: label.write_text(text)
            array=np.array([list(map(float,line.split())) for line in lines],dtype=np.float32)
            assert len(np.unique(array,axis=0))==len(lines), 'Duplicate GT requires explicit native-loader audit'
            manifest.append(dict(image_id=info['id'],source_file=info['file_name'],image=str(target),
                image_sha256=sha(target),label_sha256=sha(label),GT_count=len(lines)))
    return annotation,manifest


def execute(args,root):
    val=runtime(root)
    import torch
    from yolov5.utils.callbacks import Callbacks
    from yolov5.utils.dataloaders import create_dataloader
    from yolov5.utils.general import check_dataset
    from npu_runtime import initialize, install_nms
    device = initialize()
    library = install_nms()
    archive = args.dataset_root / "construction_safety_v1_valid/data/valid.zip"
    annotation,manifest=prepare(root, archive, args.max_images)
    checkpoint=torch.load(WEIGHT,map_location='cpu',weights_only=False)
    names=checkpoint['model'].names
    assert {i:n.lower() for i,n in names.items()}=={c['id']:c['name'] for c in annotation['categories']}
    assert checkpoint['opt']['imgsz']==640 and checkpoint['opt']['batch_size']==8
    selected=manifest[:args.max_images] if args.max_images else manifest
    ids={i['image_id'] for i in selected}
    counts=Counter(a['category_id'] for a in annotation['annotations'] if a['image_id'] in ids)
    run = args.output_root
    run.mkdir(parents=True)
    listing=root/'valid.txt';listing.write_text(''.join(i['image']+'\n' for i in selected))
    config=root/'data.yaml';write(config,dict(path=str(root/'dataset'),train=str(listing),val=str(listing),nc=17,names=list(names.values())))
    data=check_dataset(str(config),autodownload=False)
    # Use the very same native validation loader, without model forward, to check every image and GT.
    loader,dataset=create_dataloader(data['val'],640,16,32,False,pad=.5,rect=True,workers=0)
    native_counts=Counter();loaded=[]
    for _,labels,paths,_ in loader:
        loaded.extend(int(Path(p).stem) for p in paths)
        native_counts.update(map(int,labels[:,1].tolist()))
    assert len(loaded)==len(ids) and set(loaded)==ids and native_counts==counts
    options=dict(data=str(config),weights=str(WEIGHT),batch_size=16,imgsz=640,conf_thres=.001,
        iou_thres=.6,max_det=300,task='val',device=args.device,workers=0,single_cls=False,
        augment=False,half=True,plots=False,save_json=False,project=str(run.parent),name=run.name,exist_ok=True)
    protocol=dict(sequence=60,model_id='keremberke/yolov5n-construction-safety',weight_sha256=sha(WEIGHT),
        archive_sha256=sha(archive),annotation_source='Original data/valid.zip/_annotations.coco.json',
        dataset_relation='original validation source',source_images=selected,model_names=names,
        options=options,loader=dict(rect=True,pad=.5,stride=32),multi_label_nms=True,
        packages={'yolov5': version('yolov5'), 'ipython': version('ipython')},software={n:version(n) for n in ['yolov5','torch','torchvision','numpy','Pillow','ipython']},
        training_record={k:checkpoint['opt'][k] for k in ['epochs','batch_size','imgsz','seed']},
        reference_AP50=.36535576104287554,reference_url='https://huggingface.co/keremberke/yolov5n-construction-safety',
        runtime='Ascend 910B FP16, native YOLOv5 7.0.6 val.run')
    write(run/'protocol.json',protocol)
    seen=[];predictions=[];callbacks=Callbacks()
    def image_end(pred,predn,path,names,image):
        val.save_one_json(predn,predictions,path,list(range(17)))
    def batch_end(batch_i,im,targets,paths,shapes,preds):
        if im.device != device or im.dtype != torch.float16:
            raise RuntimeError(f"Unexpected validator input {im.device}, {im.dtype}")
        seen.extend(int(Path(p).stem) for p in paths)
    callbacks.register_action('on_val_image_end',callback=image_end)
    callbacks.register_action('on_val_batch_end',callback=batch_end)
    status=dict(state='running',total_images=len(ids),completed_images=0,device=args.device,dtype='float16')
    write(run/'status.json',status)
    try:
        result,maps,map50s,times=val.run(**options,callbacks=callbacks)
        assert len(seen)==len(ids) and set(seen)==ids, 'Native inference skipped/duplicated images'
        write(run/'predictions.json', predictions)
        write(run/'expected_ids.json', seen)
        write(run/'timing.json', dict(device=args.device, scope='synchronized native forward, after warmup',
            model_call_seconds=float(times[1])*len(seen)/1000, native_ms_per_image=list(map(float,times))))
        status.update(state='smoke_complete' if args.max_images else 'complete',predictions_sha256=sha(run/'predictions.json'))
        print(f'60号完成：{run}',flush=True)
    except BaseException as exc:
        status.update(state='failed',error=repr(exc));raise
    finally:
        status.update(completed_images=len(seen),processed_image_ids=seen);write(run/'status.json',status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=10)
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error("--max-images must be nonnegative")
    with tempfile.TemporaryDirectory(prefix="ascend-yolov5n-safety-") as tmp:
        execute(args, Path(tmp))
