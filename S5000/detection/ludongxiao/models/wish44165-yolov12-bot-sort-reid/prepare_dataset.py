"""Extract the paired Anti-UAV Track 3 validation frames and publish COCO boxes."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image


def prepare(archive, dataset):
    images_dir = dataset / "images"
    labels_dir = dataset / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(exist_ok=True)
    images, annotations, excluded = [], [], []
    clipped = 0
    with ZipFile(archive) as source:
        entries = {PurePosixPath(name).name: name for name in source.namelist()
                   if PurePosixPath(name).parent == PurePosixPath("AntiUAV_train_val/val")}
        image_names = sorted(name for name in entries if name.endswith(".jpg"))
        for name in image_names:
            label = PurePosixPath(name).with_suffix(".txt").name
            if label not in entries:
                excluded.append(name)
                continue
            data, labels = source.read(entries[name]), source.read(entries[label])
            with Image.open(BytesIO(data)) as image:
                width, height = image.size
            (images_dir / name).write_bytes(data)
            (labels_dir / label).write_bytes(labels)
            image_id = len(images) + 1
            sequence, frame = PurePosixPath(name).stem.rsplit("_", 1)
            images.append(dict(
                id=image_id, file_name=name, width=width, height=height,
                sequence=sequence, frame=int(frame), sha256=hashlib.sha256(data).hexdigest(),
            ))
            for line in labels.decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                category, cx, cy, w, h = map(float, line.split())
                if category != 0:
                    raise ValueError(f"Unexpected label {category} in {label}")
                x1, y1 = (cx - w / 2) * width, (cy - h / 2) * height
                x2, y2 = (cx + w / 2) * width, (cy + h / 2) * height
                xyxy = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
                clipped += xyxy != (x1, y1, x2, y2)
                left, top, right, bottom = xyxy
                box_width, box_height = right - left, bottom - top
                if box_width <= 0 or box_height <= 0:
                    raise ValueError(f"Nonpositive bbox in {label}")
                annotations.append(dict(
                    id=len(annotations) + 1, image_id=image_id, category_id=1,
                    bbox=[left, top, box_width, box_height], area=box_width * box_height, iscrowd=0,
                ))
    truth = dict(images=images, categories=[dict(id=1, name="uav")], annotations=annotations)
    target = dataset / "annotations/instances_val.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(truth, separators=(",", ":")) + "\n")
    report = dict(images=len(images), boxes=len(annotations), clipped_boxes=clipped,
                  images_without_label_file=excluded, source_split="AntiUAV_train_val/val",
                  annotations_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (dataset / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.dataset)
