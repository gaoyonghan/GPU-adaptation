"""Verify Roboflow football-players-detection v1 and convert its original validation labels."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

NAMES = ['ball', 'goalkeeper', 'player', 'referee']
ID = 'roboflow-football-players-detection-v1'
URL = 'https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/1'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    args = parser.parse_args()
    import yaml
    from PIL import Image
    root = args.dataset_root.resolve(strict=True)
    source = root / 'source'
    config = yaml.safe_load((source/'data.yaml').read_text())
    assert config['names'] == NAMES and config['nc'] == 4
    rf = config['roboflow']
    assert (rf['workspace'],rf['project'],rf['version']) == ('roboflow-jvuqo','football-players-detection-3zvbc',1)
    metadata = json.loads((root/'roboflow_version.json').read_text())
    assert metadata['version']['id'] == 'roboflow-jvuqo/football-players-detection-3zvbc/1'
    assert metadata['version']['splits'] == dict(train=612,valid=38,test=13)
    categories = [dict(id=i+1,name=name) for i,name in enumerate(NAMES)]
    splits = {}
    for split, expected in [('train',612),('valid',38),('test',13)]:
        image_root = source/split/'images'
        labels = source/split/'labels'
        images = sorted(p for p in image_root.iterdir() if p.is_file())
        assert len(images) == expected and len({p.stem for p in images}) == len(images)
        assert {p.stem for p in images} == {p.stem for p in labels.glob('*.txt')}
        records, annotations, negatives = [], [], []
        for index,path in enumerate(images,1):
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width,height = image.size
            records.append(dict(id=index,file_name=path.name,width=width,height=height))
            label = labels/(path.stem+'.txt')
            lines = [(n,line) for n,line in enumerate(label.read_text().splitlines(),1) if line.strip()]
            if not lines:
                negatives.append(index)
            for number,line in lines:
                values = list(map(float,line.split()))
                assert len(values)==5 and all(math.isfinite(v) for v in values),(label,number)
                cls,cx,cy,w,h = values
                assert cls==int(cls) and int(cls) in range(4),(label,number)
                assert 0<=cx<=1 and 0<=cy<=1 and 0<w<=1 and 0<h<=1,(label,number)
                box = [(cx-w/2)*width,(cy-h/2)*height,w*width,h*height]
                annotations.append(dict(id=len(annotations)+1,image_id=index,category_id=int(cls)+1,
                    bbox=box,area=box[2]*box[3],iscrowd=0,source_class_id=int(cls),
                    source_label=label.relative_to(root).as_posix(),source_line=number))
        report = dict(images=len(records),boxes=len(annotations),negative_images=len(negatives),
                      category_box_counts=dict(Counter(a['category_id'] for a in annotations)))
        if split == 'valid':
            target = root/'annotations/instances_valid.json'
            write(target,dict(info=dict(description='Roboflow football-players-detection v1 original full validation split',
                source_url=URL,conversion='Normalized YOLO center xywh to pixel COCO xywh; source class +1; no clipping/filtering'),
                images=records,annotations=annotations,categories=categories))
            report.update(images_dir='source/valid/images',annotations='annotations/instances_valid.json',
                          annotations_sha256=sha256(target))
        splits[split] = report
    files = []
    for path in sorted(source.rglob('*')):
        assert not path.is_symlink()
        if path.is_file():
            files.append(dict(path=path.relative_to(root).as_posix(),size=path.stat().st_size,sha256=sha256(path)))
    files.append(dict(path='roboflow_version.json',size=(root/'roboflow_version.json').stat().st_size,
                      sha256=sha256(root/'roboflow_version.json')))
    archive = root/'archive.zip'
    write(root/'dataset_manifest.json',dict(schema='original-football-dataset/v1',id=ID,
        name='Roboflow / football-players-detection',workspace='roboflow-jvuqo',
        project='football-players-detection-3zvbc',version=1,source_url=URL,license=rf['license'],
        categories=categories,splits=splits,files=files,fallback_coco2017=False,
        archive=dict(path='archive.zip',size=archive.stat().st_size,sha256=sha256(archive)),
        selection_evidence='Checkpoint training data path: /content/datasets/football-players-detection-1/data.yaml; same v1 dataset name and four labels; source v1 predates the checkpoint.',
        provenance_limitation='Publisher does not include the original data.yaml or full Roboflow URL in the model repository. Source identity is corroborated by training metadata and matching labels; exact training export bytes are not independently proven.'))
    print('ORIGINAL_DATASET_PREPARED',json.dumps(splits),flush=True)


if __name__ == '__main__':
    main()
