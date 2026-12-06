"""CheXpert validation CSV and image loading; no metric computation."""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class CheXpertValidation(Dataset):
    def __init__(
        self, root, labels, transform, max_samples=None, uncertain_to_zero=False
    ):
        self.root = Path(root)
        self.transform = transform
        with (self.root / "valid.csv").open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = {"Path", *labels} - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Missing CheXpert columns: {sorted(missing)}")
            records = list(reader)
        self.full_count = len(records)
        self.samples = []
        self.paths = []
        for row in records[:max_samples]:
            relative = Path(row["Path"])
            if relative.parts[0] == "CheXpert-v1.0-small":
                relative = Path(*relative.parts[1:])
            path = self.root / relative
            if not path.is_relative_to(self.root) or not path.is_file():
                raise FileNotFoundError(f"Missing validation image: {path}")
            values = []
            for name in labels:
                value = float(row[name]) if row[name].strip() else 0.0
                if uncertain_to_zero and value == -1:
                    value = 0.0
                if value not in (0, 1):
                    raise ValueError(f"Unsupported GT {value} for {name}: {relative}")
                values.append(int(value))
            self.paths.append(path)
            self.samples.append({"sample_id": relative.as_posix(), "labels": values})
        if not self.samples:
            raise ValueError("The requested validation split is empty")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, index
