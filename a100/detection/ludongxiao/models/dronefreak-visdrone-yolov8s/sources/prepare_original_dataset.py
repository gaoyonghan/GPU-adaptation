"""Prepare the complete original VisDrone2019-DET val split using the author's YOLO converter."""
import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inference'))
from coco_output import read_json,write_json,sha256
NAMES=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor','others']
ALIASES={'pedestrians':1,'people':2,'bicycle':3,'car':4,'van':5,'truck':6,
         'tricycle':7,'awning_tricycle':8,'bus':9,'motor':10,'others':11,'ignore_regions':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True)
    args=parser.parse_args()
    from PIL import Image
    root=args.dataset_root.resolve(strict=True)
    source=root/'source'
    archive=root/'VisDrone2019-DET-val.zip'
    assert sha256(archive)=='abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9'
    reference_path=ROOT/'sources/original_dataset_research/hf_val_reference.json'
    reference=read_json(reference_path)
    assert reference['revision']=='3c3b9e9bd44c91121c1fc19fce428f0e6b71bba2'
    hf={x['file_name']:x for x in reference['samples']}
    images=sorted((source/'images').glob('*.jpg'))
    assert len(images)==len(hf)==548 and {p.name for p in images}==set(hf)
    converter=ROOT/'sources/original_dataset_research/visdrone_to_yolo.py'
    spec=importlib.util.spec_from_file_location('author_visdrone_converter',converter)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.convert_to_yolo(source/'images',source/'annotations',root/'yolo/labels/val',
                           filter_ignored=True,filter_crowd=True,create_yaml=False)
    records=[];annotations=[];excluded=[];native_counts=Counter();scored_native=[]
    for index,path in enumerate(images,1):
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width,height=image.size
        ref=hf[path.name]
        assert (width,height,path.stat().st_size)==(ref['width'],ref['height'],ref['size_bytes'])
        label=source/'annotations'/(path.stem+'.txt')
        rows=[]
        for number,line in enumerate(label.read_text().splitlines(),1):
            if not line.strip():continue
            row=list(map(int,line.rstrip(',').split(',')))
            assert len(row)==8,(label,number)
            left,top,w,h,score,category,truncation,occlusion=row
            native_counts[category]+=1;rows.append(tuple(row))
            if score==0 or category==0 or w<=0 or h<=0:
                excluded.append(dict(file_name=path.name,source_line=number,values=row))
            else:
                scored_native.append(dict(image_id=index,source_line=number,values=row))
        # Verify all original boxes and flags, including ignored regions,
        # against the exact HF source named in the model card.
        actual=Counter((row[5],*row[:4],row[6],row[7]) for row in rows)
        expected=Counter((ALIASES[o['label']],
            int(round(o['bounding_box'][0]*width)),int(round(o['bounding_box'][1]*height)),
            int(round(o['bounding_box'][2]*width)),int(round(o['bounding_box'][3]*height)),
            o['truncation'],o['occlusion']) for o in ref['objects'])
        assert actual==expected,('HF original annotations differ',path.name)
        records.append(dict(id=index,file_name=path.name,width=width,height=height))
        original_kept=[x for x in scored_native if x['image_id']==index]
        yolo=root/'yolo/labels/val'/(path.stem+'.txt')
        lines=[l for l in yolo.read_text().splitlines() if l.strip()]
        assert len(lines)==len(original_kept)
        for number,(line,original) in enumerate(zip(lines,original_kept),1):
            cls,cx,cy,w,h=map(float,line.split())
            assert cls==int(cls) and int(cls)+1==original['values'][5]
            assert all(math.isfinite(v) for v in [cx,cy,w,h]) and w>0 and h>0
            bbox=[(cx-w/2)*width,(cy-h/2)*height,w*width,h*height]
            annotations.append(dict(id=len(annotations)+1,image_id=index,category_id=int(cls)+1,
                bbox=bbox,area=bbox[2]*bbox[3],iscrowd=0,source_native_bbox=original['values'][:4],
                source_native_score=original['values'][4],source_truncation=original['values'][6],
                source_occlusion=original['values'][7],source_native_line=original['source_line'],
                source_yolo_label=yolo.relative_to(root).as_posix(),source_yolo_line=number))
    counts=Counter(a['category_id'] for a in annotations)
    assert len(annotations)==38759 and counts.get(11,0)==0
    assert len(excluded)==1410
    categories=[dict(id=i+1,name=n) for i,n in enumerate(NAMES)]
    target=root/'annotations/instances_val.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    write_json(target,dict(info=dict(description='VisDrone2019-DET original val, author-converted YOLO labels',
        conversion='Author converter: remove score0/category0; category-1; normalized clamp and six-decimal YOLO; convert to pixel COCO xywh and source ID+1.',
        ignore_policy='No additional ignored-region overlap filtering; matches ordinary YOLO-label evaluation, not official VisDrone challenge evaluation.'),
        images=records,annotations=annotations,categories=categories))
    write_json(root/'annotations/excluded_native_rows.json',excluded)
    provenance=root/'provenance';provenance.mkdir(exist_ok=True)
    shutil.copyfile(reference_path,provenance/'hf_val_reference.json')
    shutil.copyfile(converter,provenance/'visdrone_to_yolo.py')
    # Standard YOLO resolves source/images/*.jpg to source/labels/*.txt.
    # Keep the author's output under yolo/ as provenance as well.
    (source/'labels').mkdir(exist_ok=True)
    for label in sorted((root/'yolo/labels/val').glob('*.txt')):
        shutil.copyfile(label,source/'labels'/label.name)
    yaml_text='train: null\nval: source/images\nnc: 11\nnames:\n'+''.join(f'  - {n}\n' for n in NAMES)
    (root/'data.yaml').write_text(yaml_text)
    files=[]
    for folder in [source,root/'yolo',provenance]:
        for p in sorted(folder.rglob('*')):
            assert not p.is_symlink()
            if p.is_file():files.append(dict(path=p.relative_to(root).as_posix(),size=p.stat().st_size,sha256=sha256(p)))
    write_json(root/'dataset_manifest.json',dict(schema='visdrone-original-val/v1',
        id='visdrone2019-det-val-dronefreak',name='VisDrone2019-DET',split='val',
        model='dronefreak/visdrone-yolov8s',hf_repository='Voxel51/VisDrone2019-DET',
        hf_revision=reference['revision'],source_url='https://huggingface.co/datasets/Voxel51/VisDrone2019-DET',
        original_source_url='https://github.com/VisDrone/VisDrone-Dataset',license='CC BY-NC-SA 3.0 (upstream notice)',
        converter_repository='dronefreak/VisDrone-dataset-python-toolkit',
        converter_revision='256ca77f9f4875c25180d58db47d1d6a1d66ec0b',converter_sha256=sha256(converter),
        archive=dict(path=archive.name,size=archive.stat().st_size,sha256=sha256(archive)),
        categories=categories,native_category_counts=dict(native_counts),excluded_rows=len(excluded),
        splits=dict(val=dict(images=548,boxes=38759,images_dir='source/images',annotations='annotations/instances_val.json',
            annotations_sha256=sha256(target),category_box_counts=dict(counts))),
        files=files,fallback_coco2017=False,
        scoring_scope='Original eleven-label network; ten categories have GT; category11 others has zero GT and COCOeval excludes undefined AP from the mean.',
        limitation='Full original validation split; model-card reported numbers use test. Shared COCO bbox maxDets100, not the official VisDrone challenge ignored-region scoring.'))
    print('VISDRONE_ORIGINAL_VAL_PREPARED',548,len(annotations),len(excluded),dict(counts),flush=True)


if __name__=='__main__':main()
