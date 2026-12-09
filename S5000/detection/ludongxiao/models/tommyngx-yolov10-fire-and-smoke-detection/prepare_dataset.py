"""Prepare the ISFire-4 test split for the Fire and Smoke checkpoint."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image
import yaml


ARCHIVE_SHA256 = "fb90a9bfed10f3f00529e2a8d8c512d5f92d8d2e19baac8135e6bdb751722ce9"
PAPER = "https://doi.org/10.1371/journal.pone.0362869"
FIRE = 0
SMOKE = 1
COARSE_CLASSES = {"black smoke": SMOKE, "white-gray smoke": SMOKE,
                  "blue fire": FIRE, "yellow-orange fire": FIRE}
COCO_CATEGORIES = [dict(id=1, name="Fire"), dict(id=2, name="Smoke")]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(root):
    archive = root / "archives/Dataset.zip"
    assert file_hash(archive) == ARCHIVE_SHA256
    image_dir = root / "images/test"
    label_dir = root / "labels/test"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    counts = Counter()

    with ZipFile(archive) as source:
        test_images = sorted(
            PurePosixPath(name) for name in source.namelist()
            if PurePosixPath(name).parts[-3:-1] == ("test", "images")
            and PurePosixPath(name).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
        assert len(test_images) == len({path.stem for path in test_images}) == 703
        config = yaml.safe_load(source.read(str(test_images[0].parents[2] / "data.yaml")))
        names = config["names"]
        coarse_ids = {index: COARSE_CLASSES[names[index]] for index in range(len(names))}
        for image_id, path in enumerate(test_images, 1):
            payload = source.read(str(path))
            with Image.open(io.BytesIO(payload)) as image:
                width, height = image.size
                assert image.getexif().get(274, 1) == 1
            (image_dir / path.name).write_bytes(payload)
            images.append(dict(id=image_id, file_name=path.name, width=width, height=height))

            label = path.parents[1] / "labels" / f"{path.stem}.txt"
            rows = source.read(str(label)).decode().splitlines()
            converted = []
            for row in rows:
                if row.strip():
                    fine_id, x, y, w, h = row.split()
                    label_id = coarse_ids[int(fine_id)]
                    converted.append(f"{label_id} {x} {y} {w} {h}")
                    center_x, center_y, box_width, box_height = map(float, (x, y, w, h))
                    left = (center_x - box_width / 2) * width
                    top = (center_y - box_height / 2) * height
                    box_width *= width
                    box_height *= height
                    annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=label_id + 1,
                                            bbox=[left, top, box_width, box_height],
                                            area=box_width * box_height, iscrowd=0))
                    counts[label_id] += 1
            (label_dir / label.name).write_text("".join(f"{line}\n" for line in converted), encoding="utf-8")

    assert counts == {FIRE: 543, SMOKE: 535}, counts
    truth = dict(images=images, annotations=annotations, categories=COCO_CATEGORIES)
    target = root / "annotations.json"
    staging = target.with_suffix(".part")
    staging.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    staging.replace(target)
    info = dict(name="ISFire-4: Indoor Fire and Smoke Detection Dataset", split="test",
                source="Project's archived full ISFire-4 release", paper=PAPER, archive_sha256=ARCHIVE_SHA256,
                images=len(images), annotations_by_class={"Fire": counts[FIRE], "Smoke": counts[SMOKE]},
                class_mapping=COARSE_CLASSES)
    (root / "provenance.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(images)} test images, {counts[FIRE]} Fire and {counts[SMOKE]} Smoke boxes.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    prepare(parser.parse_args().dataset)
