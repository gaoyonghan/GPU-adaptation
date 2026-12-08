"""Read the published ImageNet-1K validation Parquet files."""
from pathlib import Path

from datasets import load_dataset


class Images:
    def __init__(self, raw, samples):
        self.raw = raw
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.raw[index]["image"].convert("RGB")


def load(root, model, kind, max_samples=None, mapping=None, vocab=None):
    root = Path(root).resolve()
    data_dir = root / "data"
    files = [data_dir / f"validation-{i:05d}-of-00014.parquet" for i in range(14)]
    if set(data_dir.glob("validation-*.parquet")) != set(files):
        raise ValueError(f"Expected the 14 published validation Parquet shards in {data_dir}")

    raw = load_dataset("parquet", data_files={"validation": [str(p) for p in files]},
                       split="validation")
    if len(raw) != 50_000:
        raise ValueError(f"Expected 50,000 ImageNet validation images, found {len(raw)}")

    categories = [
        {"id": int(index), "name": str(name)}
        for index, name in sorted(model.config.id2label.items(), key=lambda item: int(item[0]))
    ]
    if {category["id"] for category in categories} != set(range(1000)):
        raise ValueError("Expected the ImageNet-1K classifier label space")
    labels = [int(label) for label in raw["label"]]
    if set(labels) != set(range(1000)):
        raise ValueError("Expected the ImageNet-1K dataset label space")

    if max_samples is not None:
        labels = labels[:max_samples]
    if not labels:
        raise ValueError("Empty test split")
    samples = [
        {"sample_id": f"image_{i:08d}", "label": label}
        for i, label in enumerate(labels)
    ]
    dataset_info = {
        "id": "ILSVRC/imagenet-1k",
        "root": str(root),
        "split": "validation",
        "scope": "debug_subset" if max_samples is not None else "full_split",
        "gt_space": "model_class_ids",
        "shards": [p.relative_to(root).as_posix() for p in files],
    }
    return Images(raw, samples), categories, dataset_info
