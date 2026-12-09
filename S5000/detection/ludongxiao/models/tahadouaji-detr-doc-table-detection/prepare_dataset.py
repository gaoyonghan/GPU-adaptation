"""Convert the official ICDAR 2019 cTDaR Track A test archive to COCO bbox format."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image


ARCHIVES = {
    "TRACKA_test.zip": "9d919af14a8a59d0ab68e55a0f45e48f",
    "TrackA_test_GT.zip": "35f5373564fe5f73d81a4ac8523cbd71",
}


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(dataset):
    archive_dir = dataset / "archives"
    for filename, checksum in ARCHIVES.items():
        assert md5(archive_dir / filename) == checksum, filename

    image_dir = dataset / "images"
    image_dir.mkdir(exist_ok=True)
    images, annotations = [], []
    domains = Counter()
    with (
        ZipFile(archive_dir / "TRACKA_test.zip") as image_zip,
        ZipFile(archive_dir / "TrackA_test_GT.zip") as label_zip,
    ):
        image_entries = [name for name in image_zip.namelist() if Path(name).name.startswith("cTDaR_")
                         and Path(name).suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")]
        image_members = {Path(name).name: name for name in image_entries}
        xml_members = sorted(name for name in label_zip.namelist() if name.endswith(".xml"))
        assert len(image_entries) == len(image_members) == len(xml_members)
        for image_id, entry in enumerate(xml_members, 1):
            page = ElementTree.fromstring(label_zip.read(entry))
            filename = page.attrib["filename"]
            image_path = image_dir / filename
            staging = image_path.with_suffix(".part")
            with image_zip.open(image_members[filename]) as source, staging.open("wb") as output:
                shutil.copyfileobj(source, output)
            staging.replace(image_path)
            with Image.open(image_path) as image:
                width, height = image.size
            images.append(dict(id=image_id, file_name=filename, width=width, height=height))
            domains["archival" if filename.startswith("cTDaR_t0") else "modern"] += 1

            for table in page.findall("table"):
                points = [tuple(map(float, point.split(","))) for point in table.find("Coords").attrib["points"].split()]
                xs, ys = zip(*points)
                left, top = min(xs), min(ys)
                width, height = max(xs) - left, max(ys) - top
                annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=1,
                                        bbox=[left, top, width, height], area=width * height, iscrowd=0))

    assert len({row["file_name"] for row in images}) == len(images) == 439
    assert len(annotations) == 715
    truth = dict(images=images, annotations=annotations, categories=[dict(id=1, name="table")])
    target = dataset / "annotations.json"
    staging = target.with_suffix(".part")
    staging.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    staging.replace(target)
    provenance = dict(dataset="ICDAR 2019 Competition on Table Detection and Recognition (cTDaR) Track A",
                      split="official test", source="https://zenodo.org/records/3239032",
                      archives_md5=ARCHIVES, archive_images=len(image_entries), images=len(images),
                      page_domains=domains, table_boxes=len(annotations), coordinates="enclosing xywh of XML Coords")
    (dataset / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(images)} pages with {len(annotations)} table annotations.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    prepare(parser.parse_args().dataset)
