"""Verify complete Roboflow YOLO exports and convert valid/test without relabelling images."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

NAMES = ['racket', 'tennis_ball', 'bottom-dead-zone', 'court', 'left-doubles-alley',
         'left-service-box', 'net', 'right-doubles-alley', 'right-service-box', 'top-dead-zone']
ALIASES = {name: name for name in NAMES}
ALIASES.update({'tennis ball': 'tennis_ball', 'tennisball': 'tennis_ball'})
SOURCES = [
    dict(id='tennis-ball-detection-v6', workspace='viren-dhanwani', project='tennis-ball-detection', version=6),
    dict(id='dataset1-yx5qr-v3', workspace='tesi-mpvmr', project='dataset1-yx5qr', version=3),
    dict(id='tennis-court-keypoints-v1', workspace='tenniscv-yywpa', project='tennis-court-keypoints', version=1),
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--sources', nargs='+', choices=[s['id'] for s in SOURCES],
                        default=['tennis-court-keypoints-v1'])
    args = parser.parse_args()
    import yaml
    from PIL import Image
    root = args.dataset_root.resolve(strict=True)
    prepared = []
    for spec in SOURCES:
        if spec['id'] not in args.sources:
            continue
        folder = root / spec['id']
        source = folder / 'source'
        config = yaml.safe_load((source / 'data.yaml').read_text())
        provenance = config.get('roboflow', {})
        for key in ('workspace', 'project', 'version'):
            if provenance.get(key) != spec[key]:
                raise ValueError(f'{spec["id"]}: export provenance differs: {key}')
        local_names = config['names']
        if isinstance(local_names, dict):
            local_names = [local_names[i] for i in range(len(local_names))]
        mapping = {i: NAMES.index(ALIASES[name]) + 1 for i, name in enumerate(local_names)}
        if len(set(mapping.values())) != len(mapping):
            raise ValueError('Ambiguous class aliases')
        categories = [dict(id=k, name=NAMES[k - 1]) for k in sorted(mapping.values())]
        inventory = []
        for path in sorted(source.rglob('*')):
            if path.is_symlink():
                raise ValueError('Source must contain real files')
            if path.is_file():
                inventory.append(dict(path=path.relative_to(folder).as_posix(), size=path.stat().st_size,
                                      sha256=sha256(path)))
        split_reports = {}
        for split in ('train', 'valid', 'test'):
            image_dir = source / split / 'images'
            label_dir = source / split / 'labels'
            images = sorted(p for p in image_dir.iterdir() if p.is_file()) if image_dir.is_dir() else []
            if not images:
                if split == 'train':
                    raise ValueError('A complete source export, including train, is required for provenance')
                continue
            if len({p.stem for p in images}) != len(images):
                raise ValueError('Duplicate image stems')
            labels = sorted(label_dir.glob('*.txt'))
            if {p.stem for p in images} != {p.stem for p in labels}:
                raise ValueError(f'{spec["id"]}/{split}: missing or extra labels')
            records, annotations, negatives = [], [], []
            for index, path in enumerate(images, 1):
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height = image.size
                records.append(dict(id=index, file_name=path.name, width=width, height=height))
                label = label_dir / (path.stem + '.txt')
                lines = [(n, line) for n, line in enumerate(label.read_text().splitlines(), 1) if line.strip()]
                if not lines:
                    negatives.append(index)
                for number, line in lines:
                    values = list(map(float, line.split()))
                    if not values or not all(math.isfinite(v) for v in values):
                        raise ValueError(f'Invalid YOLO box: {label}:{number}')
                    cls = values[0]
                    polygon = None
                    if len(values) == 5:
                        _, cx, cy, w, h = values
                        box = [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]
                    elif len(values) >= 7 and len(values) % 2 == 1:
                        xs, ys = values[1::2], values[2::2]
                        if not all(0 <= v <= 1 for v in values[1:]):
                            raise ValueError(f'Invalid normalized polygon: {label}:{number}')
                        cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
                        w, h = max(xs)-min(xs), max(ys)-min(ys)
                        box = [min(xs)*width, min(ys)*height, w*width, h*height]
                        polygon = [v * (width if i % 2 == 0 else height)
                                   for i, v in enumerate(values[1:])]
                    else:
                        raise ValueError(f'Invalid YOLO box/polygon: {label}:{number}')
                    if cls != int(cls) or int(cls) not in mapping or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        raise ValueError(f'Invalid YOLO values: {label}:{number}')
                    annotations.append(dict(id=len(annotations) + 1, image_id=index,
                        category_id=mapping[int(cls)], bbox=box, area=box[2] * box[3], iscrowd=0,
                        source_class_id=int(cls), source_label=label.relative_to(folder).as_posix(),
                        source_line=number))
                    if polygon is not None:
                        annotations[-1]['segmentation'] = [polygon]
                        annotations[-1]['source_geometry'] = 'polygon; bbox=min/max of all original polygon vertices'
            report = dict(images=len(records), boxes=len(annotations), negative_images=len(negatives),
                          category_box_counts=dict(Counter(a['category_id'] for a in annotations)))
            if split != 'train':
                target = folder / f'annotations/instances_{split}.json'
                write(target, dict(info=dict(description=f'{spec["id"]} original {split} split',
                    conversion='YOLO box or polygon to pixel COCO bbox; polygons use min/max vertices; area=bbox area for detection; no clipping/filtering; original model ID+1'),
                    images=records, annotations=annotations, categories=categories))
                report.update(images_dir=f'source/{split}/images', annotations=target.relative_to(folder).as_posix(),
                              annotations_sha256=sha256(target))
            split_reports[split] = report
        manifest = dict(schema='courtside-original-source/v1', **spec,
            source_url=f'https://universe.roboflow.com/{spec["workspace"]}/{spec["project"]}/dataset/{spec["version"]}',
            exact_publisher_combined_training_version_verified=False,
            source_classes=local_names, categories=categories, source_to_category=mapping,
            splits=split_reports, files=inventory)
        archive = folder / 'archive.zip'
        if archive.is_file():
            manifest['archive'] = dict(path='archive.zip', size=archive.stat().st_size, sha256=sha256(archive))
        write(folder / 'dataset_manifest.json', manifest)
        prepared.append(dict(id=spec['id'], manifest=f'{spec["id"]}/dataset_manifest.json',
                             manifest_sha256=sha256(folder / 'dataset_manifest.json'), splits=split_reports))
        print('PREPARED', spec['id'], json.dumps(split_reports), flush=True)
    write(root / 'dataset_manifest.json', dict(schema='courtside-original-datasets/v1',
        model='Davidsv/CourtSide-Computer-Vision-v1', datasets=prepared,
        evaluation_policy='Separate source/split scoring on annotated categories; no pooled ten-class AP',
        fallback_coco2017=False,
        limitation='Publisher cites these source projects but did not release its combined training dataset, exact versions or split membership.'))


if __name__ == '__main__':
    main()
