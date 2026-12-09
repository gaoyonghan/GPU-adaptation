"""Convert the complete Kaggle Car License Plate Detection v1 archive to COCO."""
import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

REPO = "andrewmvd/car-plate-detection"
ARCHIVE_SHA256 = "d12013de766fb6fe3b0aa81b898ad10e93dd34fab9e541c5a446b524e67a217d"


def prepare(dataset):
    archive_path = dataset / "car-plate-detection.zip"
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == ARCHIVE_SHA256
    (dataset / "images").mkdir(exist_ok=True)
    (dataset / "voc").mkdir(exist_ok=True)
    images, annotations = [], []
    with ZipFile(archive_path) as archive:
        xml_paths = sorted(
            (name for name in archive.namelist() if name.startswith("annotations/") and name.endswith(".xml")),
            key=lambda name: int(Path(name).stem.removeprefix("Cars")),
        )
        for image_id, name in enumerate(xml_paths, 1):
            xml = archive.read(name)
            source = ElementTree.fromstring(xml)
            file_name = source.findtext("filename")
            width = int(source.findtext("size/width"))
            height = int(source.findtext("size/height"))
            (dataset / "voc" / Path(name).name).write_bytes(xml)
            (dataset / "images" / file_name).write_bytes(archive.read(f"images/{file_name}"))
            images.append(dict(id=image_id, file_name=file_name, width=width, height=height))
            for obj in source.findall("object"):
                assert obj.findtext("name") == "licence"
                xmin, ymin, xmax, ymax = [int(obj.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax")]
                box_width, box_height = xmax - xmin, ymax - ymin
                annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=1,
                    bbox=[xmin, ymin, box_width, box_height], area=box_width * box_height, iscrowd=0))

    assert len(images) == 433 and len(annotations) == 471
    scoring = {
        "info": {"description": "Kaggle Car License Plate Detection v1"},
        "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "license plate"}],
    }
    payload = (json.dumps(scoring, indent=2) + "\n").encode()
    (dataset / "annotations.json").write_bytes(payload)
    manifest = {
        "title": "Car License Plate Detection", "repository": REPO, "version": 1,
        "split": "all", "predefined_split": False,
        "source_url": f"https://www.kaggle.com/datasets/{REPO}",
        "archive_sha256": ARCHIVE_SHA256, "scoring_annotations_sha256": hashlib.sha256(payload).hexdigest(),
        "images": len(images), "annotations": len(annotations),
        "category_mapping": {"VOC licence": "license plate", "model license-plates": "license plate"},
        "bbox_conversion": "[xmin, ymin, xmax - xmin, ymax - ymin]",
    }
    (dataset / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(images)} images and {len(annotations)} license-plate boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    prepare(parser.parse_args().dataset)
