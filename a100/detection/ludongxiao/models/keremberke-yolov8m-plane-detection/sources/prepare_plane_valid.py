"""Verify and stage the publisher's complete Overhead Plane Detector v4 validation export."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
from coco_output import sha256, write_json

REVISION = "3cde19e1bd95af17f0bd5b24cec75b249814b0f4"
ARCHIVE_SHA = "f217315602cc2977c69f8fcc3f14d8253e40eb5b3820b7378dcad79c7525954d"
SOURCE = f"https://huggingface.co/datasets/keremberke/plane-detection/resolve/{REVISION}/data/valid.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    root = parser.parse_args().dataset
    archive = root / "valid.zip"
    assert sha256(archive) == ARCHIVE_SHA and archive.stat().st_size == 3939295
    image_root = root / "images"
    annotations = root / "annotations"
    image_root.mkdir(exist_ok=True)
    annotations.mkdir(exist_ok=True)
    with ZipFile(archive) as source:
        original = source.read("_annotations.coco.json")
        data = json.loads(original)
        assert data["info"]["version"] == "4"
        assert len(data["images"]) == 50 and len(data["annotations"]) == 45
        assert {row["id"]: row["name"] for row in data["categories"]} == {0: "planes"}
        ids = {row["id"] for row in data["images"]}
        assert len(ids) == 50
        assert len({row["image_id"] for row in data["annotations"]}) == 45
        assert set(source.namelist()) == {row["file_name"] for row in data["images"]} | {"_annotations.coco.json"}
        for row in data["images"]:
            name = row["file_name"]
            assert Path(name).name == name and name.endswith(".jpg")
            image = image_root / name
            image.write_bytes(source.read(name))
            with Image.open(image) as picture:
                assert picture.size == (row["width"], row["height"])
                picture.verify()
    assert [row["id"] for row in data["annotations"]] == list(range(45))
    assert all(row["image_id"] in ids and row["category_id"] == 0
               and row["iscrowd"] == 0 for row in data["annotations"])
    original_path = annotations / "_annotations.coco.json"
    original_path.write_bytes(original)
    # COCOeval uses match value 0 as its unmatched sentinel.
    scoring = dict(data, annotations=[dict(row, id=row["id"] + 1) for row in data["annotations"]])
    scored_path = annotations / "instances.json"
    write_json(scored_path, scoring)
    write_json(root / "dataset_manifest.json", dict(
        name="Overhead Plane Detector", version=4, version_name="raw images",
        repository="keremberke/plane-detection", hf_revision=REVISION, config="full", split="valid",
        model="keremberke/yolov8m-plane-detection", source_url=SOURCE,
        roboflow_url="https://universe.roboflow.com/skybot-cam/overhead-plane-detector/dataset/4",
        license="CC BY 4.0", author="SkyBot Cam", images=50, gt_boxes=45, negative_images=5,
        categories=data["categories"], archive=archive.name, archive_sha256=ARCHIVE_SHA,
        original_annotations=original_path.relative_to(root).as_posix(),
        original_annotations_sha256=sha256(original_path),
        annotations=scored_path.relative_to(root).as_posix(), annotations_sha256=sha256(scored_path),
        scoring_annotation_id_rule="source annotation id + 1; all other fields unchanged",
        image_sha256={row["file_name"]: sha256(image_root / row["file_name"]) for row in data["images"]}))
    print("Overhead Plane Detector v4 / valid: 50 images, 45 boxes, 5 negative images.", flush=True)


if __name__ == "__main__":
    main()
