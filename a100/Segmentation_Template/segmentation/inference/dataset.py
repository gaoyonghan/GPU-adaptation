"""读取样本清单及标注，定义推理输入和输出，并读写预测缓存分片。"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .components.datasets.sources import dataset_paths

PREDICTION_CACHE_SCHEMA = "deferred-predictions/v1"

METRICS = ("mIoU", "IoU", "Mask AP@[.50:.95]", "AP50", "AP75")


def read_json(path):
    """读取顶层为对象的 JSON 并拒绝非标准数值常量。"""

    def reject(value):
        """拦截 JSON 中的 NaN 和无穷大等非有限值。"""
        raise ValueError(f"Non-finite JSON value: {value}")

    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path, value):
    """将字典或序列保存为格式化 JSON，避免非有限浮点数进入缓存。"""
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def sha256(path):
    """分块计算数据、清单或输出文件的 SHA-256。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _zip_index(archive):
    """校验成员名称唯一，并对 ZIP 文件名、大小和 CRC 索引计算摘要。"""
    rows = [(info.filename, info.file_size, info.CRC) for info in archive.infolist()]
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("Duplicate archive members")
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


class CacheWriter:
    """按样本顺序将预测写入未压缩的 ZIP 分片，避免聚集全部预测。"""

    def __init__(self, directory, shard_bytes=256 * 1024 * 1024):
        """设置分片大小及位置，初始化记录索引和样本 ID 集合。"""
        self.directory, self.shard_bytes = Path(directory), shard_bytes
        self.archive, self.shards = None, []
        self.count, self.shard_count, self.array_number = 0, 0, 0
        self.sample_ids = set()

    def __enter__(self):
        """创建缓存目录并返回可供上下文管理的写入器。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        return self

    def _encode(self, value, prefix):
        """递归编码预测记录，将数组存为 NPY 成员并在 JSON 中引用。"""
        import numpy as np

        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Object arrays cannot be cached without pickle")
            member = f"{prefix}/array_{self.array_number:06d}.npy"
            self.array_number += 1
            with self.archive.open(member, "w", force_zip64=True) as stream:
                np.save(stream, value, allow_pickle=False)
            return {"type": "array", "member": member}
        if isinstance(value, np.generic):
            return self._encode(value.item(), prefix)
        if isinstance(value, dict):
            return {
                "type": "dict",
                "items": [
                    [self._encode(k, prefix), self._encode(v, prefix)]
                    for k, v in value.items()
                ],
            }
        if isinstance(value, (list, tuple)):
            return {
                "type": "tuple" if isinstance(value, tuple) else "list",
                "items": [self._encode(item, prefix) for item in value],
            }
        if isinstance(value, bytes):
            return {"type": "bytes", "value": base64.b64encode(value).decode("ascii")}
        if isinstance(value, Path):
            return str(value)
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise TypeError(f"Unsupported prediction cache value: {type(value).__name__}")

    def add(self, record):
        """校验顺序及样本 ID，写入记录并在达到大小阈值时关闭分片。"""
        if record["index"] != self.count or record["sample_id"] in self.sample_ids:
            raise ValueError(
                "Cache records must have unique IDs and contiguous indices"
            )
        if self.archive is None:
            self.path = self.directory / f"predictions_{len(self.shards):05d}.zip"
            self.archive = zipfile.ZipFile(
                self.path, "x", compression=zipfile.ZIP_STORED, allowZip64=True
            )
            self.shard_count = 0
        prefix = f"samples/{self.count:08d}"
        self.array_number = 0
        encoded = self._encode(record, prefix)
        self.archive.writestr(
            prefix + "/record.json", json.dumps(encoded, allow_nan=False)
        )
        self.count += 1
        self.shard_count += 1
        self.sample_ids.add(record["sample_id"])
        if self.archive.fp.tell() >= self.shard_bytes:
            self._close_shard()

    def _close_shard(self):
        """关闭当前分片并保存大小、记录数及索引摘要。"""
        if self.archive is not None:
            fingerprint = _zip_index(self.archive)
            self.archive.close()
            self.archive = None
            self.shards.append(
                {
                    "name": self.path.name,
                    "bytes": self.path.stat().st_size,
                    "count": self.shard_count,
                    "index_sha256": fingerprint,
                }
            )

    def finish(self):
        """提交最后一个分片并返回完整分片清单。"""
        self._close_shard()
        return self.shards

    def __exit__(self, *exc):
        """退出写入上下文时关闭当前分片。"""
        self._close_shard()


def read_cache(cache):
    """校验缓存状态、格式和分片覆盖，返回可用于读取记录的清单。"""
    cache = Path(cache)
    manifest = read_json(cache / "manifest.json")
    if (
        manifest.get("schema_version") != PREDICTION_CACHE_SCHEMA
        or manifest.get("status") != "complete"
    ):
        raise ValueError("Prediction cache is not complete or has an unknown schema")
    count = manifest.get("dataset", {}).get("count")
    if type(count) is not int or count < 1:
        raise ValueError("Invalid cache sample count")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("Missing prediction shards")
    observed = 0
    for index, shard in enumerate(shards):
        name = f"predictions_{index:05d}.zip"
        path = cache / name
        if shard.get("name") != name or path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or invalid prediction shard: {name}")
        if path.stat().st_size != shard.get("bytes"):
            raise ValueError(f"Prediction shard size changed: {name}")
        if type(shard.get("count")) is not int or shard["count"] < 1:
            raise ValueError("Invalid shard count")
        observed += shard["count"]
    if observed != count:
        raise ValueError("Prediction cache coverage is incomplete")
    return manifest


def _decode(archive, value, prefix, consumed):
    """按缓存类型标记还原数组和容器，并校验 ZIP 成员引用的唯一性。"""
    import numpy as np

    if not isinstance(value, dict):
        return value
    kind = value.get("type")
    if kind == "array":
        member = value["member"]
        if (
            not member.startswith(prefix + "/array_")
            or not member.endswith(".npy")
            or member in consumed
        ):
            raise ValueError("Invalid or duplicate cached array reference")
        consumed.add(member)
        with archive.open(member) as stream:
            array = np.load(stream, allow_pickle=False)
            if stream.read(1):
                raise ValueError("Trailing bytes in cached NPY array")
        return array
    if kind == "dict":
        return {
            _decode(archive, k, prefix, consumed): _decode(archive, v, prefix, consumed)
            for k, v in value["items"]
        }
    if kind in ("tuple", "list"):
        items = [_decode(archive, item, prefix, consumed) for item in value["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "bytes":
        return base64.b64decode(value["value"], validate=True)
    raise ValueError(f"Unknown cached value type: {kind}")


def iter_records(cache, manifest):
    """按连续索引逐条解码预测，并核对分片摘要、样本 ID 和记录总数。"""
    count, identifiers = 0, set()
    for shard in manifest["shards"]:
        with zipfile.ZipFile(Path(cache) / shard["name"]) as archive:
            if _zip_index(archive) != shard.get("index_sha256"):
                raise ValueError("Prediction shard index changed: " + shard["name"])
            members = archive.namelist()
            records = [entry for entry in members if entry.endswith("/record.json")]
            expected = [
                f"samples/{index:08d}/record.json"
                for index in range(count, count + shard["count"])
            ]
            if records != expected:
                raise ValueError("Missing or unordered prediction records")
            consumed = set()
            for _ in range(shard["count"]):
                prefix = f"samples/{count:08d}"
                name = prefix + "/record.json"
                consumed.add(name)
                value = _decode(
                    archive, json.loads(archive.read(name)), prefix, consumed
                )
                if value["index"] != count or value["sample_id"] in identifiers:
                    raise ValueError("Cached prediction indices/IDs are inconsistent")
                identifiers.add(value["sample_id"])
                yield value
                count += 1
            if set(members) != consumed:
                raise ValueError("Unreferenced cache members")
    if count != manifest["dataset"]["count"]:
        raise ValueError("Prediction cache sample count mismatch")


def make_request(model, config, args):
    """从模型配置和命令行选定数据集，记录本次推理参数及样本清单摘要。"""
    entries = config["datasets"]
    selected = (
        next((item for item in entries if item["name"] == args.dataset), None)
        if args.dataset
        else entries[0]
    )
    if selected is None:
        raise ValueError(f"Unknown dataset {args.dataset} for {model.name}")
    name = selected["name"]
    root = args.dataset_root.expanduser().resolve()
    _, manifests = dataset_paths(root, name)
    metadata = manifests / "dataset_manifest.json"
    request = {
        "source_manifest_sha256": sha256(manifests / "evaluation_samples.jsonl"),
        "dataset_manifest_sha256": sha256(metadata) if metadata.is_file() else None,
        "dataset_root": str(root),
        "dataset": name,
        "split": args.split or selected["split"],
        "seed": args.seed if args.seed is not None else config.get("seed", 42),
        "precision": args.precision,
        "device": args.device,
        "threads": args.threads,
        "warmup": args.warmup,
        "limit": args.limit,
    }
    return request, {
        **config,
        **selected.get("protocol", {}),
        "cpu_threads": args.threads,
    }


@dataclass
class Sample:
    """保存一个样本的图像、标注、可评测像素和来源信息。"""

    sample_id: str
    image: Image.Image
    target: Any = None
    instances: list = field(default_factory=list)
    valid_mask: Any = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Prediction:
    """保存适配器返回的类别掩码、实例、前向耗时及扩展信息。"""

    semantic: Any = None
    instances: list = field(default_factory=list)
    forward_seconds: float | None = None
    metadata: dict = field(default_factory=dict)


class ManifestDataset:
    """按样本清单读取 ADE20K 和 PPM-100 的图像和标注。"""

    def __init__(self, root, name, split, config):
        """校验清单摘要、样本标识和数据划分，并设置类别与评测任务。"""
        self.name = name
        self.root, self.manifest_root = dataset_paths(root, name)
        self.config = config or {}
        paths = self.manifest_root
        meta = paths / "dataset_manifest.json"
        self.manifest = read_json(meta) if meta.is_file() else {}
        sample_path = paths / "evaluation_samples.jsonl"
        if self.manifest.get("dataset_id", name) != name:
            raise ValueError(f"Dataset manifest identifies a dataset other than {name}")
        data = sample_path.read_bytes()
        expected_digest = self.manifest.get("sample_manifest_sha256")
        if (
            expected_digest is not None
            and hashlib.sha256(data).hexdigest() != expected_digest
        ):
            raise ValueError(f"Sample manifest hash changed: {sample_path}")
        rows = [
            json.loads(line)
            for line in data.decode("utf-8").splitlines()
            if line.strip()
        ]
        if self.manifest.get("sample_count", len(rows)) != len(rows):
            raise ValueError(f"Sample count differs from {meta}")
        if len({row["sample_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate sample_id values in {sample_path}")

        requested = {split} if isinstance(split, str) else set(split or [])
        available = {row["split"] for row in rows}
        self.samples = [
            row for row in rows if not requested or row["split"] in requested
        ]
        if not self.samples or requested - available:
            raise ValueError(
                f"Empty or unavailable split. Available splits: {sorted(available)}"
            )
        self.splits = sorted({row["split"] for row in self.samples})
        if name == "ADE20K":
            self.task = "semantic"
            labels = [f"ade20k_{index + 1}" for index in range(150)]
        elif name == "PPM-100":
            self.task = "binary"
            labels = ["background", "foreground"]
        else:
            raise ValueError(f"Unsupported dataset: {name}")
        self.categories = [
            {"id": index, "name": label} for index, label in enumerate(labels)
        ]
        self.ap_supported = False
        self.ap_reason = "Native annotations do not define individual instances; mask AP is not applicable."

    def __len__(self):
        """返回选择的划分包含的样本数。"""
        return len(self.samples)

    def _open(self, asset, digest):
        """检查资源路径和文件摘要，并将图像解码为独立的 PIL 对象。"""
        path = (self.root / asset["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(
                f"Asset path escapes the dataset directory: {asset['path']}"
            )
        data = path.read_bytes()
        if digest and hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Asset hash differs from the sample manifest: {path}")
        with Image.open(io.BytesIO(data)) as image:
            return image.copy()

    def load(self, index):
        """加载图像及标注，生成统一的类别掩码或二值前景和有效像素。"""
        row = self.samples[index]
        assets = {asset["role"]: asset for asset in row["assets"]}
        metadata = dict(row.get("metadata", {}))
        image_asset = assets["image"]
        mask_asset = assets.get("ground_truth") or assets["mask"]
        image = self._open(image_asset, metadata.get("image_sha256")).convert("RGB")
        mask = self._open(mask_asset, metadata.get(f"{mask_asset['role']}_sha256"))
        if image.size != mask.size:
            raise ValueError(
                f"Image and label dimensions differ for {row['sample_id']}"
            )
        metadata.update(
            dataset_id=self.name,
            dataset_root=str(self.root),
            split=row["split"],
            source_sample_id=row.get("source_sample_id", row["sample_id"]),
            source_assets=row["assets"],
        )
        if self.task == "semantic":
            raw = np.asarray(mask)
            if raw.ndim != 2 or not np.isin(raw, [*range(151), 255]).all():
                raise ValueError(
                    f"Expected 2D ADE20K labels in 0..150 or 255: {row['sample_id']}"
                )
            # ADE20K 原始标注从 1 开始，预测类别从 0 开始。有效掩码排除 0 和 255。
            valid = (raw >= 1) & (raw <= 150)
            target = np.where(valid, raw.astype(np.int16) - 1, 0)
        else:
            alpha = np.asarray(mask.convert("L"), dtype=np.float32) / 255
            threshold = float(self.config.get("gt_threshold", 0.5))
            valid = np.ones(alpha.shape, dtype=bool)
            target = (alpha >= threshold).astype(np.uint8)
            # 评测使用阈值后的前景掩码，原始 Alpha 留在样本元数据中。
            metadata.update(alpha=alpha, gt_threshold=threshold)
        return Sample(
            row["sample_id"], image, target, valid_mask=valid, metadata=metadata
        )


def load_dataset(root, name, split=None, config=None):
    """根据数据目录、名称和划分构建供推理及导出共用的数据集。"""
    return ManifestDataset(root, name, split, config)
