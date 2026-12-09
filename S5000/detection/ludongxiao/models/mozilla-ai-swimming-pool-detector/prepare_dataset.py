"""Convert the original Mozilla YOLO validation labels to COCO bbox JSON."""

import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image
from yaml import safe_load


def prepare(dataset):
    config = safe_load((dataset / "yolo_dataset.yaml").read_text())
    split = PurePosixPath("datasets") / config["val"]
    source = dataset / "source"
    source.mkdir(exist_ok=True)
    output = dataset / "annotations"
    output.mkdir(exist_ok=True)
    images, annotations = [], []
    clipped, zero_area = 0, 0
    with ZipFile(dataset / "archives/val.zip") as archive:
        names = {PurePosixPath(name) for name in archive.namelist() if not name.endswith("/")}
        jpgs = sorted(name for name in names if name.parent == split and name.suffix == ".jpg")
        labels = {name for name in names if name.parent == split and name.suffix == ".txt"}
        if labels != {image.with_suffix(".txt") for image in jpgs}:
            raise ValueError("The validation ZIP must pair every image with its original label file")
        for image_id, name in enumerate(jpgs, 1):
            image_bytes = archive.read(str(name))
            label_name = name.with_suffix(".txt")
            label_bytes = archive.read(str(label_name))
            (source / name.name).write_bytes(image_bytes)
            (source / label_name.name).write_bytes(label_bytes)
            with Image.open(BytesIO(image_bytes)) as image:
                width, height = image.size
            images.append(dict(id=image_id, file_name=name.name, width=width, height=height))

            for line in label_bytes.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                label, cx, cy, w, h = line.split()
                cx, cy, w, h = map(float, (cx, cy, w, h))
                x1, y1 = (cx - w / 2) * width, (cy - h / 2) * height
                x2, y2 = (cx + w / 2) * width, (cy + h / 2) * height
                bbox = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
                left, top, right, bottom = bbox
                if right <= left or bottom <= top:
                    zero_area += 1
                    continue
                if bbox != (x1, y1, x2, y2):
                    clipped += 1
                boxes_width, boxes_height = right - left, bottom - top
                annotations.append(dict(
                    id=len(annotations) + 1, image_id=image_id, category_id=int(label) + 1,
                    bbox=[left, top, boxes_width, boxes_height], area=boxes_width * boxes_height,
                    iscrowd=0,
                ))

    categories = [dict(id=index + 1, name=name) for index, name in config["names"].items()]
    with (output / "instances_val.json").open("w", encoding="utf-8") as stream:
        json.dump(dict(images=images, annotations=annotations, categories=categories), stream, indent=2)
        stream.write("\n")
    report = dict(images=len(images), scoring_boxes=len(annotations), edge_clipped_boxes=clipped,
                  discarded_zero_area_boxes=zero_area)
    (dataset / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    prepare(parser.parse_args().dataset)
