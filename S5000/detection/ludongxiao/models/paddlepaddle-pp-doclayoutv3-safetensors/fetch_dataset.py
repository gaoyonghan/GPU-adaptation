"""Download the pinned OmniDocBench evaluation images on S5000."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote

REVISION = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
URL = f"https://hf-mirror.com/datasets/opendatalab/OmniDocBench/resolve/{REVISION}"


def download(root, filename):
    image = root / "images" / filename
    if image.exists():
        return
    staging = image.with_name(image.name + ".part")
    subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location",
        "--retry", "4", "--retry-all-errors", "--connect-timeout", "12", "--max-time", "90",
        f"{URL}/images/{quote(filename)}", "--output", str(staging),
    ], check=True)
    staging.replace(image)


def main(root):
    pages = json.loads((root / "OmniDocBench.json").read_text(encoding="utf-8"))
    files = [Path(page["page_info"]["image_path"]).name for page in pages]
    with ThreadPoolExecutor(max_workers=24) as pool:
        for count, _ in enumerate(pool.map(lambda name: download(root, name), files), 1):
            if count % 100 == 0 or count == len(files):
                print(f"OmniDocBench: {count}/{len(files)} pages", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

