"""Verify the official Manga109-s panel boxes against the archived COCO annotation."""
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree
import argparse
import json


def prepare(dataset, reference):
    books = (dataset / "books.txt").read_text(encoding="utf-8-sig").split()
    images, annotations = [], []
    for book in books:
        pages = ElementTree.parse(dataset / "annotations.v2021.12.30" / f"{book}.xml")
        for page in pages.findall("./pages/page"):
            index = int(page.attrib["index"])
            image_id = len(images) + 1
            images.append(dict(
                id=image_id, file_name=f"{book}/{index:03d}.jpg",
                width=int(page.attrib["width"]), height=int(page.attrib["height"]),
                book=book, page_index=index,
            ))
            for frame in page.findall("frame"):
                left, top, right, bottom = (
                    int(frame.attrib[name]) for name in ("xmin", "ymin", "xmax", "ymax")
                )
                width, height = right - left, bottom - top
                annotations.append(dict(
                    id=len(annotations) + 1, image_id=image_id, category_id=1,
                    bbox=[left, top, width, height], area=width * height, iscrowd=0,
                    source_annotation_id=frame.attrib["id"],
                ))
    archived = json.loads(reference.read_bytes())
    assert len(books) == 87 and len(images) == 8519 and len(annotations) == 82124
    assert archived["images"] == images and archived["annotations"] == annotations
    assert archived["categories"] == [{"id": 1, "name": "Comic Panel"}]
    copyfile(reference, dataset / "frames_coco_v2021.12.30.json")
    print(f"{len(books)} books, {len(images)} spreads, {len(annotations)} matching frame annotations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.reference)
