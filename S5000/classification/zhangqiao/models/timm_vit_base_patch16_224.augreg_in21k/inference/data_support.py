from pathlib import Path
import csv,hashlib,json,os,re
from datetime import datetime,timedelta,timezone
SHANGHAI=timezone(timedelta(hours=8))
SYNSETS_SHA256="70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15"
EXTENSIONS={".jpeg",".jpg",".png",".bmp",".tif",".tiff",".webp"}

def now():
    return datetime.now(SHANGHAI).isoformat()

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_synsets(path):
    if sha256(path) != SYNSETS_SHA256:
        raise ValueError("Synset mapping hash differs from the pinned ImageNet-1k mapping")
    names = Path(path).read_text(encoding="utf-8").splitlines()
    if len(names) != 1000 or len(set(names)) != 1000:
        raise ValueError("Synset mapping must contain exactly 1000 unique entries")
    return names

def image_path(root, name):
    relative = Path(name)
    if relative.is_absolute():
        raise ValueError(f"Image name must be relative to --data-root: {name}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Missing image or path outside --data-root: {name}")
    if resolved.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {name}")
    return resolved

def build_samples(root, synsets, manifest=None):
    """Return (relative image path, global zero-based model class ID)."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    by_synset = {name: index for index, name in enumerate(synsets)}
    samples = []
    if manifest is not None:
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            if "file_name" not in fields or not fields.intersection({"wnid", "class_id"}):
                raise ValueError("Manifest requires file_name and wnid or class_id columns")
            for line, row in enumerate(reader, 2):
                if None in row:
                    raise ValueError(f"Malformed manifest CSV at line {line}")
                name = (row.get("file_name") or "").strip()
                wnid = (row.get("wnid") or "").strip()
                class_id = (row.get("class_id") or "").strip()
                if "wnid" in fields and wnid not in by_synset:
                    raise ValueError(f"Unknown or missing wnid at manifest line {line}: {wnid}")
                if "class_id" in fields and not re.fullmatch(r"[0-9]+", class_id):
                    raise ValueError(f"Invalid model class_id at manifest line {line}: {class_id}")
                target = by_synset[wnid] if wnid else int(class_id)
                if not 0 <= target < 1000:
                    raise ValueError(f"Model class_id outside 0..999 at manifest line {line}")
                if wnid and class_id and target != int(class_id):
                    raise ValueError(f"wnid and class_id disagree at manifest line {line}")
                image_path(root, name)
                samples.append((name, target))
    else:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            relative = path.relative_to(root)
            if len(relative.parts) < 2 or relative.parts[0] not in by_synset:
                raise ValueError(f"Image needs a known wnid directory or a CSV manifest: {relative}")
            image_path(root, relative)
            samples.append((relative.as_posix(), by_synset[relative.parts[0]]))
    seen = set()
    for name, _ in samples:
        resolved = image_path(root, name)
        if resolved in seen:
            raise ValueError(f"Duplicate image path in dataset: {name}")
        seen.add(resolved)
    if not samples:
        raise ValueError("No labeled images found")
    return samples

def init_worker_threads(worker_id, *, output_dir):
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    record = {"worker_id": worker_id, "pid": os.getpid(),
              "cpu_threads": torch.get_num_threads(),
              "cpu_interop_threads": torch.get_num_interop_threads()}
    if (record["cpu_threads"], record["cpu_interop_threads"]) != (1, 1):
        raise RuntimeError("DataLoader worker thread settings differ from 1/1")
    folder = Path(output_dir) / "worker_threads"
    folder.mkdir(exist_ok=True)
    (folder / f"worker_{worker_id}.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")

class ImageDataset:
    def __init__(self, root, samples):
        self.root = root
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image

        name, _ = self.samples[index]
        try:
            with Image.open(self.root / name) as image:
                rgb = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Unable to decode image: {name}") from exc
        return index, rgb

class ImageCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        import torch
        indices, images = zip(*rows)
        return list(indices), torch.stack([self.processor(image) for image in images])
