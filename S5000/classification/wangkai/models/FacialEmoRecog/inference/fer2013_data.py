import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


class FER2013(Dataset):
    """Decode the original CSV pixels and preserve its source row identity."""

    def __init__(self, csv_path, processor, split="PrivateTest", limit=None):
        self.csv_path = Path(csv_path).expanduser().resolve(strict=True)
        self.processor = processor
        self.split = split
        self.mapping = json.loads(
            Path(__file__).with_name("label_mapping.json").read_text(encoding="utf-8")
        )
        before = self.csv_path.stat()
        digest = file_hash(self.csv_path)
        self.samples = []
        self.pixel_bytes = []
        self.source_labels = []
        self.source_counts = Counter()
        self.mapped_counts = Counter()
        self.usage_counts = Counter()
        with self.csv_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"emotion", "pixels", "Usage"}.issubset(reader.fieldnames or []):
                raise ValueError("The CSV must contain emotion, pixels and Usage.")
            for row_index, row in enumerate(reader):
                usage = row["Usage"]
                label = int(row["emotion"])
                if not 0 <= label < len(self.mapping["source_labels"]):
                    raise ValueError(f"Invalid FER2013 label at source row {row_index}")
                self.usage_counts[usage] += 1
                if usage != split or (limit is not None and len(self.samples) >= limit):
                    continue
                values = [int(value) for value in row["pixels"].split()]
                if len(values) != 48 * 48:
                    raise ValueError(f"Expected 2,304 pixels at source row {row_index}")
                content = bytes(values)
                target = self.mapping["source_to_model"][str(label)]
                sample_id = f"{self.csv_path.name}:{usage}:{row_index:08d}"
                self.samples.append((sample_id, target))
                self.pixel_bytes.append(content)
                self.source_labels.append(label)
                self.source_counts[label] += 1
                self.mapped_counts[target] += 1
        after = self.csv_path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("The FER2013 CSV changed while it was being read.")
        self.total_rows = sum(self.usage_counts.values())
        self.split_rows = self.usage_counts[split]
        if not self.samples:
            raise ValueError(f"No selected labeled rows with Usage={split!r}.")
        self.sources = [{
            "file": self.csv_path.name,
            "bytes": after.st_size,
            "mtime_ns": after.st_mtime_ns,
            "sha256": digest,
            "rows": self.total_rows,
            "usage_counts": dict(self.usage_counts),
            "selected_split": split,
            "split_rows": self.split_rows,
            "selected_rows": len(self.samples),
            "row_index_basis": "zero-based data row excluding the CSV header",
        }]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_id, target = self.samples[index]
        with Image.frombytes("L", (48, 48), self.pixel_bytes[index]) as original:
            pixels = self.processor(
                images=original.convert("RGB"), return_tensors="pt"
            )["pixel_values"][0]
        return pixels, target, sample_id, self.source_labels[index]

    def verify_sources_unchanged(self):
        stat = self.csv_path.stat()
        source = self.sources[0]
        if (stat.st_size, stat.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
            raise RuntimeError("The FER2013 CSV changed during inference.")
