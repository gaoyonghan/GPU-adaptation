"""Build the two-class Manga109-s-v2026 scope and verify the archived COCO binding."""
from collections import Counter
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree
import argparse
import json


def prepare(dataset, reference):
    books = (dataset / "books.txt").read_text(encoding="utf-8-sig").split()
    images, annotations, missing = [], [], []
    categories = [{"id": 1, "name": "frame"}, {"id": 2, "name": "text"}]
    for book in books:
        tree = ElementTree.parse(dataset / "annotations" / f"{book}.xml")
        for page in tree.findall("./pages/page"):
            index = int(page.attrib["index"])
            name = f"{book}/{index:03d}.jpg"
            if not (dataset / "images" / name).is_file():
                assert not len(page), name
                missing.append(name)
                continue
            image_id = len(images) + 1
            images.append(dict(id=image_id, file_name=name,
                width=int(page.attrib["width"]), height=int(page.attrib["height"]),
                book=book, page_index=index))
            for category in categories:
                for element in page.findall(category["name"]):
                    left, top, right, bottom = (
                        int(element.attrib[key]) for key in ("xmin", "ymin", "xmax", "ymax")
                    )
                    width, height = right-left, bottom-top
                    annotations.append(dict(id=len(annotations)+1, image_id=image_id,
                        category_id=category["id"], bbox=[left, top, width, height],
                        area=width*height, iscrowd=0, source_annotation_id=element.attrib["id"]))
    archive = json.loads(reference.read_bytes())
    assert len(books) == 87 and len(images) == 8519
    assert Counter(row["category_id"] for row in annotations) == {1: 82124, 2: 123212}
    assert missing == [row["file_name"] for row in archive["info"]["excluded_missing_empty_pages"]]
    assert archive["images"] == images and archive["annotations"] == annotations
    assert archive["categories"] == categories
    copyfile(reference, dataset / "frame_text_coco_v2026.json")
    print(f"{len(books)} books, {len(images)} spreads and {len(annotations)} aligned annotations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.reference)
