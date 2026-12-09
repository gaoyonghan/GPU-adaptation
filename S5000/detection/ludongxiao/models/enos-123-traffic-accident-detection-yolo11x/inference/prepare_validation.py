"""Import the 295-image validation split from the Roboflow v1 COCO JSON export."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile

from PIL import Image

from coco_output import sha256, write_json

PROJECT = Path(__file__).resolve().parents[5]
TARGET = PROJECT / "dataset/roboflow-traffic-accident-detection-v1-val"
SOURCE = "https://universe.roboflow.com/hilmantm/traffic-accident-detection/dataset/1"
CATEGORIES = {"accident": 1, "vehicle": 2}


def prepare(archive, target):
    if target.exists():
        raise FileExistsError(f"Dataset already exists: {target}")
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        candidates = [
            name for name in names
            if PurePosixPath(name).parts[-2:] == ("valid", "_annotations.coco.json")
        ]
        if len(candidates) != 1:
            raise ValueError("Expected one valid/_annotations.coco.json in a Roboflow COCO JSON ZIP.")
        annotations_path = PurePosixPath(candidates[0])
        source = json.loads(bundle.read(candidates[0]))
        image_rows = source["images"]
        if len(image_rows) != 295 or len({row["id"] for row in image_rows}) != len(image_rows):
            raise ValueError("The v1 validation split must contain 295 unique image IDs.")
        mapped = {
            row["id"]: CATEGORIES[row["name"].strip().lower()]
            for row in source["categories"] if row["name"].strip().lower() in CATEGORIES
        }
        if set(mapped.values()) != set(CATEGORIES.values()) or len(mapped) != len(CATEGORIES):
            raise ValueError("The export must contain exactly one accident and one vehicle category.")
        image_ids = {row["id"]: index for index, row in enumerate(image_rows, 1)}
        converted = []
        for row in source["annotations"]:
            box = row["bbox"]
            if len(box) != 4 or not all(math.isfinite(value) for value in box) or min(box[2:]) <= 0:
                raise ValueError(f"Invalid box in source annotation {row['id']}.")
            area = row.get("area", box[2] * box[3])
            if not math.isfinite(area) or area <= 0 or row.get("iscrowd", 0) not in (0, 1):
                raise ValueError(f"Invalid area or crowd flag in source annotation {row['id']}.")
            converted.append(dict(row, id=len(converted) + 1, image_id=image_ids[row["image_id"]],
                                  category_id=mapped[row["category_id"]], area=area, iscrowd=row.get("iscrowd", 0)))
        counts = Counter(row["category_id"] for row in converted)
        if counts.keys() != set(CATEGORIES.values()):
            raise ValueError("Both categories require validation boxes.")

        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".roboflow-val-", dir=target.parent) as temporary:
            stage = Path(temporary) / "dataset"
            (stage / "images").mkdir(parents=True)
            (stage / "annotations").mkdir()
            validated = []
            filenames = set()
            for row in image_rows:
                name = PurePosixPath(row["file_name"])
                if (name.name != row["file_name"] or "\\" in row["file_name"]
                        or name.name in filenames or not name.name):
                    raise ValueError(f"Invalid or repeated validation filename {row['file_name']!r}.")
                filenames.add(name.name)
                entry = str(annotations_path.parent / name)
                if names.count(entry) != 1:
                    raise ValueError(f"Missing or repeated ZIP member {entry}.")
                image_path = stage / "images" / name
                with bundle.open(entry) as image_in, image_path.open("xb") as image_out:
                    shutil.copyfileobj(image_in, image_out)
                with Image.open(image_path) as image:
                    if image.size != (row["width"], row["height"]) or image.size != (640, 640):
                        raise ValueError(f"Image dimensions differ from the v1 export: {name}")
                    image.verify()
                validated.append(dict(row, id=image_ids[row["id"]]))
            write_json(stage / "annotations/instances.json", dict(
                source, images=validated, annotations=converted,
                categories=[{"id": category, "name": name} for name, category in CATEGORIES.items()],
            ))
            write_json(stage / "source_manifest.json", {
                "source": SOURCE, "publisher": "hilmantm", "license": "CC BY 4.0",
                "split": "valid", "images": len(validated),
                "category_box_counts": {name: counts[category] for name, category in CATEGORIES.items()},
                "archive_sha256": sha256(archive),
                "source_annotation": candidates[0],
                "annotations_sha256": sha256(stage / "annotations/instances.json"),
            })
            if target.exists():
                raise FileExistsError(f"Dataset already exists: {target}")
            stage.rename(target)
    return len(validated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path, help="Roboflow v1 COCO JSON export from the model's dataset.")
    args = parser.parse_args()
    print(f"Imported {prepare(args.zip.resolve(strict=True), TARGET)} images into {TARGET}")
