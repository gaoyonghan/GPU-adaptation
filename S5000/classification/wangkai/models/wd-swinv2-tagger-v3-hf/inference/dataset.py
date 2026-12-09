from collections import Counter
import hashlib
import io
import zipfile
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

ARCHIVE_SHA = "8655665a5adc7fc28b982be075c4e42269b66f50bc5f55b7b33ada4a8924e098"
REVISION = "1b0f7054c795b945a77ce0246d43c9597f602c59"

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def normalize(name):
    return name.strip().lower().replace("_", " ")

class DanbooruDataset(Dataset):
    def __init__(self, archive, processor, labels, limit):
        self.archive = archive.resolve(strict=True)
        if sha256(self.archive) != ARCHIVE_SHA:
            raise ValueError("Danbooru archive SHA-256 mismatch.")
        self.processor = processor
        self.labels = labels
        self.scope = [i for i, name in enumerate(labels) if not name.startswith("rating:")]
        lookup = {}
        for i in self.scope:
            name = labels[i]
            key = normalize(name[len("character:"):] if name.startswith("character:") else name)
            if key in lookup:
                raise ValueError(f"Ambiguous model tag mapping: {key}")
            lookup[key] = i
        self.samples = []
        unmatched = Counter()
        total = matched = 0
        with zipfile.ZipFile(self.archive) as archive_file:
            names = archive_file.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive members.")
            files = set(names)
            texts = sorted(n for n in names if n.endswith(".txt"))
            if len(texts) != 5000:
                raise ValueError("Expected 5,000 tagged images.")
            for text in texts:
                image = text[:-4] + ".jpg"
                if image not in files:
                    raise ValueError(f"Missing image for {text}.")
                tags = {normalize(x) for x in archive_file.read(text).decode("utf-8").split(",") if x.strip()}
                matches = sorted({lookup[tag] for tag in tags if tag in lookup})
                total += len(tags)
                matched += sum(tag in lookup for tag in tags)
                unmatched.update(tag for tag in tags if tag not in lookup)
                self.samples.append({"sample_id":image, "labels":matches})
        self.manifest_count = len(self.samples)
        if limit is not None:
            if limit > self.manifest_count: raise ValueError("--limit exceeds dataset size.")
            self.samples = self.samples[:limit]
        self.mapping_report = {
            "scope":"full archive before --limit",
            "images":self.manifest_count, "selected_images":len(self.samples),
            "source_tag_occurrences":total, "matched_tag_occurrences":matched,
            "unmatched_tag_occurrences":total-matched,
            "unmatched_unique_tags":len(unmatched),
            "unmatched_top_100":unmatched.most_common(100),
            "excluded_rating_labels":[x for x in labels if x.startswith("rating:")],
            "normalization":"lowercase; trim; underscore to space; strip character: prefix from model label",
        }

    def __len__(self): return len(self.samples)

    def __getitem__(self, index):
        name = self.samples[index]["sample_id"]
        with zipfile.ZipFile(self.archive) as archive_file:
            image_bytes = archive_file.read(name)
        with Image.open(io.BytesIO(image_bytes)) as image:
            pixels = self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"][0]
        if tuple(pixels.shape) != (3,448,448) or not torch.isfinite(pixels).all():
            raise ValueError(f"Invalid preprocessed image {name}")
        return pixels
