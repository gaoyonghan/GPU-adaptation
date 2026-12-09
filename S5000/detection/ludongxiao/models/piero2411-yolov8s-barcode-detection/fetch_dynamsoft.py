"""Fetch the pinned Dynamsoft Verified Collection and verify each Git blob."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


REPOSITORY = "Dynamsoft/datasets-from-dynamsoft"
REVISION = "f598e00470491e4138e80fd4b69515f38be5f2d2"
COLLECTION = "challenging-images"
API = f"https://api.github.com/repos/{REPOSITORY}/contents/{COLLECTION}?ref={REVISION}"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{COLLECTION}"


def get(url):
    request = Request(url, headers={"User-Agent": "s5000-barcode-benchmark"})
    with urlopen(request, timeout=40) as response:
        return response.read()


def fetch(dest):
    dest.mkdir(parents=True, exist_ok=True)
    files = {row["name"]: row for row in json.loads(get(API)) if row["type"] == "file"}

    def download(name):
        entry = files[name]
        file = dest / name
        data = file.read_bytes() if file.exists() else get(f"{RAW}/{quote(name)}")
        expected = f"blob {len(data)}\0".encode() + data
        assert hashlib.sha1(expected).hexdigest() == entry["sha"], name
        assert len(data) == entry["size"], name
        file.write_bytes(data)
        return dict(file=name, bytes=len(data), git_blob=entry["sha"], sha256=hashlib.sha256(data).hexdigest())

    annotation = download("annotations.json")
    truth = json.loads((dest / "annotations.json").read_bytes())
    names = sorted(row["file"] for row in truth["images"])
    assert len(names) == len(set(names)) == truth["total_images"] == 68
    with ThreadPoolExecutor(max_workers=8) as workers:
        images = list(workers.map(download, names))
    manifest = dict(repository=REPOSITORY, revision=REVISION, collection=COLLECTION,
                    files=[annotation, *images])
    (dest / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(images)} source images and the original annotation verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    fetch(args.destination)
