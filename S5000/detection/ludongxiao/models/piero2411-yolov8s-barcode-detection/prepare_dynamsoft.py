"""Convert the Dynamsoft Verified Collection quadrilaterals to COCO boxes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageOps


CATEGORIES = [{"id": 0, "name": "barcode"}, {"id": 1, "name": "qrcode"}]
QR_FORMATS = {"QR_CODE", "QRCode"}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def convert(data):
    original = data / "original"
    manifest = read_json(original / "source_manifest.json")
    for item in manifest["files"]:
        assert sha256((original / item["file"]).read_bytes()).hexdigest() == item["sha256"], item["file"]
    collection = read_json(original / "annotations.json")
    images, annotations = [], []
    formats, classes = Counter(), Counter()
    clipped = 0
    for image_id, sample in enumerate(sorted(collection["images"], key=lambda item: item["file"]), start=1):
        with Image.open(original / sample["file"]) as image:
            width, height = ImageOps.exif_transpose(image).size
        images.append(dict(id=image_id, file_name=sample["file"], width=width, height=height))
        for barcode in sample["barcodes"]:
            encoding = barcode["format"]
            category = int(encoding in QR_FORMATS)
            xs, ys = zip(*barcode["points"])
            bounds = (min(xs), min(ys), max(xs), max(ys))
            left, top = max(bounds[0], 0), max(bounds[1], 0)
            right, bottom = min(bounds[2], width), min(bounds[3], height)
            clipped += (left, top, right, bottom) != bounds
            box_width, box_height = right - left, bottom - top
            assert box_width > 0 and box_height > 0, sample["file"]
            annotations.append(dict(
                id=len(annotations) + 1, image_id=image_id, category_id=category,
                bbox=[left, top, box_width, box_height], area=box_width * box_height, iscrowd=0,
            ))
            formats[encoding] += 1
            classes[CATEGORIES[category]["name"]] += 1
    assert len(images) == collection["total_images"] == 68
    assert len(annotations) == collection["total_barcodes"] == 514
    write_json(data / "annotations_test.json", dict(images=images, categories=CATEGORIES, annotations=annotations))
    info = dict(
        name="Dynamsoft Verified Collection", subset="challenging-images", split="external test",
        revision=manifest["revision"], images=len(images), annotations=len(annotations),
        classes=dict(classes), source_formats=dict(sorted(formats.items())), clipped_boxes=clipped,
        coordinates="Public viewer EXIF orientation, axis-aligned enclosure clipped to the image",
        label_mapping="QR_CODE and QRCode to qrcode; all other published formats to barcode",
        original_annotation_sha256=manifest["files"][0]["sha256"],
    )
    write_json(data / "dataset_info.json", info)
    print(f"{len(images)} images, {len(annotations)} boxes, classes {dict(classes)}, clipped boxes {clipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    convert(parser.parse_args().dataset)
