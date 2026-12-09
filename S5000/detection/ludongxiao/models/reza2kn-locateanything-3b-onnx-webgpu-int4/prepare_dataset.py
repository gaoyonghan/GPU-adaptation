"""Extract RefCOCO UNC validation images and referring expressions from the release parquet."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as parquet


def prepare(source, destination):
    images = destination / "images"
    images.mkdir(parents=True, exist_ok=True)
    records = []
    for batch in parquet.ParquetFile(source).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            info = row["image_info"]
            pixels = row["image"]["bytes"]
            with Image.open(BytesIO(pixels)) as image:
                if image.size != (info["width"], info["height"]):
                    raise ValueError(f"Image dimensions differ for {info['file_name']}")
            (images / info["file_name"]).write_bytes(pixels)
            queries = []
            for ref in row["ref_list"]:
                annotation = ref["ann_info"]
                for sentence in ref["ref_info"]["sentences"]:
                    queries.append({
                        "sentence_id": sentence["sent_id"], "text": sentence["sent"],
                        "bbox": annotation["bbox"], "area": annotation["area"],
                        "iscrowd": annotation["iscrowd"],
                    })
            records.append({
                "image_id": info["id"], "file_name": info["file_name"],
                "width": info["width"], "height": info["height"],
                "sha256": hashlib.sha256(pixels).hexdigest(), "queries": queries,
            })
    (destination / "refcoco_unc_val.json").write_text(json.dumps(records, ensure_ascii=False) + "\n")
    print(f"{len(records)} images, {sum(len(row['queries']) for row in records)} expressions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.parquet, args.destination)
