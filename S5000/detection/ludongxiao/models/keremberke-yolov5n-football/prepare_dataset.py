"""Extract the published football validation images and prepare COCO annotations."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

REPO = "keremberke/football-object-detection"
REVISION = "788fb2722316ee7cad1ace2f6c94e563556a1d3e"
ARCHIVE_SHA256 = "dde7550130d7cda81217655e414d6ac84631472df88a0552985315f53b6764ce"


def prepare(dataset):
    archive_path = dataset / "valid.zip"
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == ARCHIVE_SHA256
    images_dir = dataset / "images"
    images_dir.mkdir(exist_ok=True)
    with ZipFile(archive_path) as archive:
        raw = archive.read("_annotations.coco.json")
        annotations = json.loads(raw)
        for image in annotations["images"]:
            filename = image["file_name"]
            (images_dir / filename).write_bytes(archive.read(filename))

    # COCOeval uses zero to represent an unmatched annotation.
    for annotation in annotations["annotations"]:
        annotation["id"] += 1
    scoring = (json.dumps(annotations, indent=2) + "\n").encode()
    (dataset / "_annotations.coco.json").write_bytes(raw)
    (dataset / "annotations.json").write_bytes(scoring)
    manifest = {
        "title": "Football-Player-Detection", "repository": REPO,
        "revision": REVISION, "split": "validation", "archive_split": "valid",
        "images": len(annotations["images"]), "annotations": len(annotations["annotations"]),
        "categories": annotations["categories"], "annotation_id_shift": 1,
        "archive_sha256": ARCHIVE_SHA256,
        "source_annotations_sha256": hashlib.sha256(raw).hexdigest(),
        "scoring_annotations_sha256": hashlib.sha256(scoring).hexdigest(),
    }
    (dataset / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {manifest['images']} images and {manifest['annotations']} annotations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    prepare(parser.parse_args().dataset)
