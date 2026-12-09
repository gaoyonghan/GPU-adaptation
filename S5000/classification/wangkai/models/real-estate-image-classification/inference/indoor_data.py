import csv
import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class IndoorTest(Dataset):
    def __init__(self, input_dir, processor, limit=None):
        self.data_dir = Path(input_dir).expanduser().resolve(strict=True)
        self.image_dir = (self.data_dir / "test").resolve(strict=True)
        self.processor = processor
        self.mapping = {
            "bathroom": 0, "bedroom": 1, "dining_room": 2,
            "kitchen": 4, "livingroom": 5,
        }
        self.samples = []
        self.source_counts = Counter()
        self.mapped_counts = Counter()
        manifest = self.data_dir / "test_labels.csv"
        before = manifest.stat()
        digest = file_hash(manifest)
        seen = set()
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["file_name"]
                target = int(row["class_id"])
                path = (self.image_dir / name).resolve(strict=True)
                if not path.is_relative_to(self.image_dir) or name in seen:
                    raise ValueError(f"Invalid or duplicate sample {name}")
                if self.mapping.get(row["source_class"]) != target or Path(name).parts[0] != row["source_class"]:
                    raise ValueError(f"Invalid class mapping for {name}")
                if file_hash(path) != row["image_sha256"]:
                    raise ValueError(f"Image checksum mismatch for {name}")
                seen.add(name)
                self.source_counts[row["source_class"]] += 1
                if limit is None or len(self.samples) < limit:
                    self.samples.append((name, target))
                    self.mapped_counts[target] += 1
        after = manifest.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Manifest changed during preparation")
        self.total_rows = len(seen)
        if not self.samples:
            raise ValueError("No selected images")
        self.sources = [{
            "manifest": str(manifest), "sha256": digest, "bytes": after.st_size,
            "mtime_ns": after.st_mtime_ns, "rows": self.total_rows,
            "selected_rows": len(self.samples),
        }]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, target = self.samples[index]
        with Image.open(self.image_dir / name) as image:
            pixels = self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"][0]
        return pixels, target, name

    def verify_sources_unchanged(self):
        manifest = self.data_dir / "test_labels.csv"
        stat = manifest.stat()
        source = self.sources[0]
        if (stat.st_size, stat.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
            raise RuntimeError("Manifest changed during inference")
