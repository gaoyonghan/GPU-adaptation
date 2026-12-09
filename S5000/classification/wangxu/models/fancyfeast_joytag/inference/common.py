"""Pinned inputs and the JoyTag project result contract."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[3]
MODEL_ID = "fancyfeast/joytag"
MODEL_REVISION = "6b7f16331a6ccf0fdce37d5a9564715f6e772b22"
SOURCE_COMMIT = "ce0c4a451e31b69a92df24c8bcd1c0418e3e4feb"
ADAPTED_SOURCE_HASH = "3b624104636aa1beba2aba60c79748cadcf04808d6b375f96c1b5ec19e684783"
WEIGHT_HASHES = {
    "config.json": "b53ee29a8f0d6353331f455fd640c70ef45e5bd979b656f7b9983cffa3724562",
    "top_tags.txt": "32b1963a234af848643b2bbf47d8eff1f1c7889406810c57b980f41b2b9e01d0",
    "model.safetensors": "5304065c0e4fb26b265194fa2209b8dddfa2b9a7239397c1ae0f47649f91e293",
}
DATASET_REVISION = "1b0f7054c795b945a77ce0246d43c9597f602c59"
ARCHIVE_HASH = "8655665a5adc7fc28b982be075c4e42269b66f50bc5f55b7b33ada4a8924e098"
SCHEMA = "joytag-multilabel/v1"
THRESHOLD = 0.4
COUNT = 5000
TAG_COUNT = 5813


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def verify_inputs(model_dir, archive_path):
    for path in (model_dir, archive_path):
        require(path.absolute() == path.resolve(strict=True), f"Symlink or noncanonical path: {path}")
    for name, expected in WEIGHT_HASHES.items():
        require(file_hash(model_dir / name) == expected, f"Model checksum differs: {name}")
    require(file_hash(archive_path) == ARCHIVE_HASH, "Dataset archive checksum differs")
    require(file_hash(MODEL_ROOT / "inference/Models.py") == ADAPTED_SOURCE_HASH,
            "Adapted upstream source checksum differs")
    tags = (model_dir / "top_tags.txt").read_text(encoding="utf-8").splitlines()
    config = read_json(model_dir / "config.json")
    require(len(tags) == len(set(tags)) == config["n_tags"] == TAG_COUNT, "Tag vocabulary differs")
    require(config["class"] == "ViT" and config["image_size"] == 448, "Model configuration differs")
    return tags


def normalize_tag(tag):
    return tag.strip().replace("_", " ")


def load_samples(archive_path, tags):
    lookup = {normalize_tag(tag): index for index, tag in enumerate(tags)}
    require(len(lookup) == len(tags), "Normalized model tags have collisions")
    images, labels = {}, {}
    with zipfile.ZipFile(archive_path) as archive:
        names = [item.filename for item in archive.infolist() if not item.is_dir()]
        require(len(names) == len(set(names)), "Duplicate ZIP entry paths")
        for name in names:
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts, "Invalid archive path")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                require(path.stem.isdigit() and path.stem not in images, "Duplicate or invalid image ID")
                images[path.stem] = name
            elif path.suffix.lower() == ".txt":
                require(path.stem not in labels, "Duplicate label ID")
                labels[path.stem] = name
        require(len(images) == len(labels) == COUNT and images.keys() == labels.keys(),
                "Expected all 5,000 paired images and tag files")
        samples = []
        for sample_id in sorted(images, key=int):
            raw_tags = archive.read(labels[sample_id]).decode("utf-8-sig").strip().split(",")
            require(all(tag.strip() for tag in raw_tags), f"Empty tag: {sample_id}")
            normalized = sorted(set(normalize_tag(tag) for tag in raw_tags))
            targets = sorted(lookup[tag] for tag in normalized if tag in lookup)
            samples.append({"sample_id": sample_id, "image_entry": images[sample_id],
                            "label_entry": labels[sample_id], "labels": targets,
                            "source_tag_count": len(normalized),
                            "unmapped_tag_count": sum(tag not in lookup for tag in normalized)})
    return samples
