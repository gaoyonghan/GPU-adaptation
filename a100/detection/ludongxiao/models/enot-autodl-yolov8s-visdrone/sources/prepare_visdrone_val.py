"""Prepare the VisDrone2019-DET val archive using the pinned Ultralytics converter."""
from collections import Counter
import argparse
import ast
from pathlib import Path
import os
import shutil
import sys
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL / "inference"))
from coco_output import sha256, write_json

ARCHIVE = "VisDrone2019-DET-val.zip"
ARCHIVE_SHA = "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9"
CONFIG_URL = "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.0.199/ultralytics/cfg/datasets/VisDrone.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert sha256(args.archive) == ARCHIVE_SHA
    dataset = args.output
    source = dataset / "VisDrone2019-DET-val"
    dataset.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.archive, dataset / ARCHIVE)
    with ZipFile(dataset / ARCHIVE) as archive:
        for item in archive.infolist():
            path = Path(item.filename)
            if item.is_dir() or len(path.parts) != 3:
                continue
            assert path.parts[0] == source.name
            assert ((path.parts[1] == "images" and path.suffix == ".jpg")
                    or (path.parts[1] == "annotations" and path.suffix == ".txt"))
            target = dataset / path
            assert target.resolve().is_relative_to(source.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(item))

    from ultralytics import __version__
    from ultralytics.data.utils import verify_image_label
    from ultralytics import __file__ as upstream
    assert __version__ == "8.0.199"
    config = Path(upstream).parent / "cfg/datasets/VisDrone.yaml"
    shutil.copyfile(config, dataset / "VisDrone.yaml")
    spec = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert spec["val"] == "VisDrone2019-DET-val/images"
    tree = ast.parse(spec["download"])
    converter = next(node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == "visdrone2yolo")
    scope = dict(Path=Path, os=os, Image=Image, tqdm=tqdm)
    exec(compile(ast.Module(body=[converter], type_ignores=[]), str(config), "exec"), scope)
    scope["visdrone2yolo"](source)

    images, annotations, excluded = [], [], 0
    duplicates, counts = 0, Counter()
    files = sorted((source / "images").glob("*.jpg"))
    assert len(files) == len(list((source / "annotations").glob("*.txt"))) == 548
    for image_id, image in enumerate(files, 1):
        label = source / "labels" / image.with_suffix(".txt").name
        raw = source / "annotations" / label.name
        raw_lines = raw.read_text().splitlines()
        excluded += sum(line.split(",")[4] == "0" for line in raw_lines)
        # Preserve original JPEG bytes even if the runtime would repair an image.
        with image.open("rb") as stream:
            stream.seek(-2, os.SEEK_END)
            assert stream.read() == b"\xff\xd9", image
        verified, labels, (height, width), *metadata = verify_image_label(
            (str(image), str(label), "", False, 10, 0, 0))
        assert verified is not None and width > 0 and height > 0, (image, metadata)
        rows = label.read_text().splitlines() if label.exists() else []
        assert len(rows) == sum(line.split(",")[4] != "0" for line in raw_lines), image
        duplicates += len(rows) - len(labels)
        images.append(dict(id=image_id, file_name=image.name, width=width, height=height))
        for cls, cx, cy, w, h in labels:
            category = int(cls) + 1
            assert 1 <= category <= 10 and w > 0 and h > 0
            bw, bh = float(w) * width, float(h) * height
            x, y = float(cx) * width - bw / 2, float(cy) * height - bh / 2
            counts[category] += 1
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=category,
                                    bbox=[x, y, bw, bh], area=bw * bh, iscrowd=0))
    assert set(counts) == set(range(1, 11))
    categories = [dict(id=key + 1, name=value) for key, value in spec["names"].items()]
    output = dataset / "annotations/instances.json"
    output.parent.mkdir(exist_ok=True)
    write_json(output, dict(info=dict(description="VisDrone2019-DET val, Ultralytics 8.0.199 labels"),
                           images=images, annotations=annotations, categories=categories))
    write_json(dataset / "dataset_manifest.json", dict(
        name="VisDrone2019-DET", split="val", model="ENOT-AutoDL/yolov8s_visdrone",
        source_url="https://github.com/VisDrone/VisDrone-Dataset", converter_url=CONFIG_URL,
        archive=ARCHIVE, archive_sha256=ARCHIVE_SHA, converter_sha256=sha256(dataset / "VisDrone.yaml"),
        images=548, image_dir="VisDrone2019-DET-val/images", raw_annotations="VisDrone2019-DET-val/annotations",
        labels="VisDrone2019-DET-val/labels", annotations=output.relative_to(dataset).as_posix(),
        annotations_sha256=sha256(output), gt_boxes=len(annotations), score_zero_rows=excluded,
        removed_duplicate_labels=duplicates, gt_per_category=dict(sorted(counts.items()))))
    print(f"VisDrone2019-DET val: 548 images, {len(annotations)} GT, "
          f"{excluded} score-zero rows excluded, {duplicates} duplicate labels removed", flush=True)


if __name__ == "__main__":
    main()
