"""IO and sample selection for COCO pose inference."""

import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def selected_instances(annotation, image_ids):
    selected = set(image_ids)
    return sorted(
        (
            a
            for a in annotation["annotations"]
            if a["image_id"] in selected
            and a["category_id"] == 1
            and not a.get("iscrowd", 0)
            and a["num_keypoints"] > 0
        ),
        key=lambda a: (a["image_id"], a["id"]),
    )
