import hashlib
import io
import json
from collections import Counter
from itertools import chain, islice
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


class FaceParquet(IterableDataset):
    """Read embedded image bytes without extracting the shared dataset."""

    def __init__(self, data_dir, processor, limit=None):
        super().__init__()
        self.data_dir = Path(data_dir).expanduser().resolve(strict=True)
        self.processor = processor
        self.mapping = json.loads(
            Path(__file__).with_name("label_mapping.json").read_text(encoding="utf-8")
        )
        self.files = sorted(self.data_dir.glob("*.parquet"))
        if not self.files:
            raise ValueError(f"No Parquet shards found in {self.data_dir}")
        self.samples = []
        self.source_labels = []
        self.sources = []
        self.source_counts = Counter()
        self.mapped_counts = Counter()
        self.total_rows = 0
        remaining = limit
        for path in self.files:
            before = path.stat()
            digest = file_hash(path)
            with pq.ParquetFile(path) as parquet:
                metadata = json.loads(
                    (parquet.schema_arrow.metadata or {}).get(b"huggingface", b"{}")
                )
                names = metadata.get("info", {}).get("features", {}).get("label", {}).get("names")
                generators=metadata.get("info", {}).get("features", {}).get("generator", {}).get("names")
                if generators != ["Real","StyleGAN"]:
                    raise ValueError(f"Unexpected generator metadata: {generators}")
                if names != self.mapping["source_labels"]:
                    raise ValueError(f"Unexpected label space in {path.name}: {names}")
                if not {"image", "label"}.issubset(parquet.schema_arrow.names):
                    raise ValueError(f"Missing image/label columns in {path.name}")
                count = parquet.metadata.num_rows
                selected = count if remaining is None else min(count, remaining)
                labels = []
                row_index = 0
                for batch in parquet.iter_batches(columns=["label","generator"], batch_size=8192):
                    for label, generator in zip(batch.column(0).to_pylist(),batch.column(1).to_pylist()):
                        if label != generator:
                            raise ValueError(f"Label/generator inconsistency in {path.name}")
                        if not isinstance(label, int) or not 0 <= label < len(names):
                            raise ValueError(f"Invalid label in {path.name}, row {row_index}")
                        if row_index < selected:
                            target = self.mapping["source_to_model"][str(label)]
                            sample_id = f"{path.name}:{row_index:08d}"
                            self.samples.append((sample_id, target))
                            labels.append(label)
                            self.source_counts[label] += 1
                            self.mapped_counts[target] += 1
                        row_index += 1
                if row_index != count:
                    raise ValueError(f"Row count disagrees with metadata in {path.name}")
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Dataset shard changed during preparation: {path}")
            self.total_rows += count
            self.source_labels.append(labels)
            self.sources.append({
                "file": path.name,
                "bytes": after.st_size,
                "mtime_ns": after.st_mtime_ns,
                "sha256": digest,
                "rows": count,
                "selected_rows": selected,
            })
            if remaining is not None:
                remaining -= selected
        if self.total_rows != 20000 or len(self.files) != 2:
            raise ValueError("Expected the two-shard 20000-image face test split")
        if limit is None and dict(self.source_counts) != {0:10000,1:10000}:
            raise ValueError("Unexpected full-split label counts")
        if not self.samples:
            raise ValueError("The selected evaluation scope is empty.")

    def __len__(self):
        return len(self.samples)

    def __iter__(self):
        worker = get_worker_info()
        first = worker.id if worker else 0
        stride = worker.num_workers if worker else 1
        for file_index in range(first, len(self.files), stride):
            labels = self.source_labels[file_index]
            if not labels:
                continue
            path = self.files[file_index]
            with pq.ParquetFile(path) as parquet:
                batches = parquet.iter_batches(
                    columns=["image", "label"], batch_size=32, use_threads=False
                )
                records = chain.from_iterable(batch.to_pylist() for batch in batches)
                for row_index, record in enumerate(islice(records, len(labels))):
                    if record["label"] != labels[row_index]:
                        raise RuntimeError(f"Source label changed in {path.name}, row {row_index}")
                    sample_id = f"{path.name}:{row_index:08d}"
                    content = record["image"]["bytes"]
                    if not content:
                        raise ValueError(f"No embedded image bytes for {sample_id}")
                    with Image.open(io.BytesIO(content)) as original:
                        pixels = self.processor(
                            images=original.convert("RGB"), return_tensors="pt"
                        )["pixel_values"][0]
                    label = labels[row_index]
                    target = self.mapping["source_to_model"][str(label)]
                    yield pixels, target, sample_id, label

    def verify_sources_unchanged(self):
        for path, source in zip(self.files, self.sources):
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
                raise RuntimeError(f"Dataset shard changed during inference: {path}")
