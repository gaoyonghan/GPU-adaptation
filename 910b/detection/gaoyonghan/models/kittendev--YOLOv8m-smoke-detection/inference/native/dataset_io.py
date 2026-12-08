"""COCO readers and mappings from the original detection runner."""
import json
import os
from pathlib import Path
import tempfile
import zipfile
from dataclasses import dataclass
from typing import Any, Callable

from PIL import Image


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"损坏的断点文件 {path}:{line_number}") from exc
    ids = [record["image_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"断点文件包含重复 image_id: {path}")
    return records


@dataclass
class PreparedDataset:
    annotation: dict[str, Any]
    read_image: Callable[[dict[str, Any]], Image.Image]
    close: Callable[[], None]
    extras: dict[int, dict[str, Any]] | None = None


def ensure_coco_fields(annotation: dict[str, Any]) -> dict[str, Any]:
    annotation.setdefault("info", {})
    annotation.setdefault("licenses", [])
    annotation.setdefault("annotations", [])
    return annotation


def zip_member_index(archive: zipfile.ZipFile) -> tuple[set[str], dict[str, str]]:
    members = set(archive.namelist())
    by_basename: dict[str, str] = {}
    duplicates: set[str] = set()
    for member in members:
        name = Path(member).name
        if name in by_basename:
            duplicates.add(name)
        else:
            by_basename[name] = member
    for name in duplicates:
        by_basename.pop(name, None)
    return members, by_basename


def image_from_zip(archive: zipfile.ZipFile, member: str) -> Image.Image:
    with archive.open(member) as source, Image.open(source) as opened:
        return opened.convert("RGB")


def prepare_coco_single_zip(dataset: dict[str, Any], root: Path) -> PreparedDataset:
    archive = zipfile.ZipFile(root / dataset["archive"])
    annotation = ensure_coco_fields(json.loads(archive.read(dataset["annotation_member"])))
    members, basenames = zip_member_index(archive)

    def read_image(info: dict[str, Any]) -> Image.Image:
        name = info["file_name"]
        member = name if name in members else basenames.get(Path(name).name)
        if member is None:
            raise FileNotFoundError(f"图像不在 ZIP 中: {name}")
        return image_from_zip(archive, member)

    return PreparedDataset(annotation, read_image, archive.close)


def prepare_coco_directory(dataset: dict[str, Any], root: Path) -> PreparedDataset:
    base = root / dataset["path"]
    annotation = ensure_coco_fields(json.loads((base / dataset["annotation"]).read_text(encoding="utf-8")))
    image_root = base / dataset.get("images", ".")

    def read_image(info: dict[str, Any]) -> Image.Image:
        path = image_root / info["file_name"]
        if not path.is_file():
            path = image_root / Path(info["file_name"]).name
        with Image.open(path) as opened:
            return opened.convert("RGB")

    return PreparedDataset(annotation, read_image, lambda: None)


def collapse_categories(annotation: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    target_names: list[str] = []
    source_to_target_name: dict[int, str] = {}
    for category in annotation["categories"]:
        source_name = str(category["name"])
        target_name = mapping.get(source_name, source_name)
        source_to_target_name[int(category["id"])] = target_name
        if target_name not in target_names:
            target_names.append(target_name)
    target_ids = {name: index + 1 for index, name in enumerate(target_names)}
    for item in annotation["annotations"]:
        item["category_id"] = target_ids[source_to_target_name[int(item["category_id"])]]
    annotation["categories"] = [{"id": target_ids[name], "name": name} for name in target_names]
    return annotation


def normalize_label(value: str) -> str:
    aliases = {
        "aeroplane": "airplane", "motorbike": "motorcycle", "sofa": "couch",
        "tvmonitor": "tv", "diningtable": "dining table", "pottedplant": "potted plant",
        "licenseplate": "license plate", "licence plate": "license plate", "number plate": "license plate",
        "down": "down", "up": "up",
    }
    normalized = " ".join(value.lower().replace("_", " ").replace("-", " ").split())
    compact = normalized.replace(" ", "")
    return aliases.get(normalized, aliases.get(compact, normalized))


def label_mapping(model_names: dict[int, str], categories: list[dict[str, Any]]) -> dict[int, int]:
    categories_by_name = {normalize_label(str(item["name"])): int(item["id"]) for item in categories}
    mapping = {int(index): categories_by_name[normalize_label(name)] for index, name in model_names.items() if normalize_label(name) in categories_by_name}
    if len(model_names) == 1 and len(categories) == 1:
        mapping[next(iter(model_names))] = int(categories[0]["id"])
    if not mapping:
        raise RuntimeError(f"模型标签与数据集类别没有交集: model={model_names}, dataset={categories}")
    return mapping
