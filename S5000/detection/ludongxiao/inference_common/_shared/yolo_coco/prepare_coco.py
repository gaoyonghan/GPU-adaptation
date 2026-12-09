"""Prepare a shared Ultralytics validation view of the official COCO bbox data."""

import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ultralytics.data.converter import convert_coco


PROJECT = Path(__file__).resolve().parents[5]
DATASET = PROJECT / "dataset/coco2017"
VIEW = Path(os.environ.get("DETECTION_YOLO_VIEW", DATASET / "ultralytics_val2017"))


def prepare():
    if VIEW.exists():
        return
    annotation = DATASET / "annotations/instances_val2017.json"
    truth = json.loads(annotation.read_bytes())
    images = sorted(truth["images"], key=lambda row: row["id"])
    assert len(images) == 5000 and len(truth["categories"]) == 80

    with TemporaryDirectory(dir=VIEW.parent) as temp:
        work = Path(temp)
        annotations = work / "annotations"
        annotations.mkdir()
        shutil.copyfile(annotation, annotations / annotation.name)
        view = work / "view"
        convert_coco(labels_dir=str(annotations), save_dir=str(view), cls91to80=True)
        (view / "images/val2017").symlink_to(DATASET / "val2017", target_is_directory=True)
        (view / "val2017.txt").write_text(
            "".join(f"./images/val2017/{image['file_name']}\n" for image in images), encoding="utf-8",
        )
        view.rename(VIEW)


if __name__ == "__main__":
    prepare()
