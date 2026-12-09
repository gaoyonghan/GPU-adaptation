"""Run an archived ImageNet validation protocol on MTT S5000."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import gzip
import hashlib
import io
from itertools import product
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import socket
import sys
import time
import traceback
import zipfile
import zlib

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from PIL import Image


MODEL = Path(__file__).resolve().parent
REPO = MODEL.parents[3]
HELPERS = MODEL / "inference"
sys.path.insert(0, str(HELPERS))
from classification import file_hash, publish, read, write


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f"Unexpected global in dataset pickle: {module}.{name}")


class Images:
    def __init__(self, rows, transform, input_spec):
        self.rows = rows
        self.transform = transform
        self.input_spec = input_spec
        self.archive = None
        self.parquet = None
        self.container_key = None
        self.container = None
        self.payload = None
        self.archives = {}
        self.fer = None

    def indexed_bytes(self, source):
        kind, location, details = source
        if kind == "path":
            return (REPO / location).read_bytes()
        if kind == "parquet":
            import pyarrow.parquet as pq
            group, offset, column = details
            key = (location, group, column)
            if key != self.container_key:
                self.container = pq.ParquetFile(REPO / location).read_row_group(group, columns=[column])[column]
                self.container_key = key
            return self.container[offset].as_py()["bytes"]
        if kind == "fashion_idx":
            if self.container_key != location:
                with gzip.open(REPO / location, "rb") as stream:
                    self.container = stream.read()
                if self.container[:4] != b"\x00\x00\x08\x03":
                    raise ValueError("Invalid Fashion-MNIST IDX header")
                self.container_key = location
            start = 16 + 784 * details
            return self.container[start:start + 784]
        if kind == "fer_pickle":
            if self.fer is None:
                with (REPO / location).open("rb") as stream:
                    self.fer = DataOnlyUnpickler(stream).load()
            return self.fer[details]["img_bytes"]
        member, nested, crc = details
        if not nested:
            if location not in self.archives:
                self.archives[location] = zipfile.ZipFile(REPO / location)
            raw = self.archives[location].read(member)
            if crc is not None and zlib.crc32(raw) != crc:
                raise ValueError(f"Archived image CRC differs: {member}")
            return raw
        key = (location, nested)
        if key != self.container_key:
            if isinstance(self.container, zipfile.ZipFile):
                self.container.close()
            self.payload = (REPO / location)
            if nested:
                with zipfile.ZipFile(self.payload) as archive:
                    self.payload = io.BytesIO(archive.read(nested))
            self.container = zipfile.ZipFile(self.payload)
            self.container_key = key
        raw = self.container.read(member)
        if crc is not None and zlib.crc32(raw) != crc:
            raise ValueError(f"Archived image CRC differs: {member}")
        return raw

    def __len__(self):
        return len(self.rows)

    @lru_cache(maxsize=4096)
    def spider_patch(self, name):
        with Image.open(io.BytesIO(self.archive.read(name))) as source:
            return source.convert("RGB")

    def spider_image(self, record):
        if self.archive is None:
            self.archive = zipfile.ZipFile(REPO / self.input_spec["path"])
        image = Image.new("RGB", (1120, 1120))
        for row, column in product(range(5), repeat=2):
            name = record["image_name"] if (row, column) == (2, 2) else record["context_info"][f"{row}_{column}"]
            image.paste(self.spider_patch(name), (column * 224, row * 224))
        return image

    def __getitem__(self, index):
        sid, target, locator, expected = self.rows[index]
        array = None
        rotation = None
        if self.input_spec["kind"] == "indexed":
            raw = self.indexed_bytes(locator)
        elif self.input_spec["kind"] == "zip":
            if self.archive is None:
                self.archive = zipfile.ZipFile(REPO / self.input_spec["path"])
            raw = self.archive.read(locator)
        elif self.input_spec["kind"] in {"parquet", "arrow"}:
            if self.parquet is None:
                import pyarrow as pa
                column = self.input_spec.get("image_column", "image")
                self.parquet = pa.concat_tables(read_column(self.input_spec, column))[column]
            obj = self.parquet[locator].as_py()
            if isinstance(obj, dict):
                raw = obj["bytes"]
            elif self.input_spec.get("raw_arrays"):
                import numpy as np
                array = np.asarray(obj, dtype=np.uint8)
                raw = array.tobytes()
            else:
                raw = obj
        elif self.input_spec["kind"] == "cifar10":
            if self.container is None:
                self.container = read_cifar10(self.input_spec)[0]
            array = self.container[locator]
            raw = array.tobytes()
        elif self.input_spec["kind"] == "fer_csv":
            array = locator
            raw = array.tobytes()
        elif self.input_spec["kind"] == "rotated_imagenet":
            path, rotation = locator
            raw = path.read_bytes()
        elif self.input_spec["kind"] == "spider":
            with self.spider_image(locator) as stitched:
                return sid, target, hashlib.sha256(stitched.tobytes()).hexdigest(), self.transform(stitched)
        else:
            if locator.is_symlink():
                raise ValueError(f"Unexpected image symlink: {locator}")
            raw = locator.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if expected is not None and actual != expected:
            raise ValueError(f"Image differs from verified ImageNet source: {sid}")
        if array is not None:
            image = Image.fromarray(array)
        elif self.input_spec["kind"] == "indexed" and locator[0] == "fashion_idx":
            image = Image.frombytes("L", (28, 28), raw)
        else:
            image = Image.open(io.BytesIO(raw))
        with image:
            resolved = image.convert(self.input_spec.get("mode", "RGB"))
            if rotation:
                resolved = resolved.transpose(getattr(Image.Transpose, f"ROTATE_{rotation}"))
            pixels = self.transform(resolved)
        return sid, target, actual, pixels


def parquet_files(spec):
    files = sorted(REPO.glob(spec["path"]))
    if len(files) != spec["shards"] or any(path.resolve() != path or not path.is_file() for path in files):
        raise ValueError(f"Parquet shards differ from archived scope: {spec['path']}")
    return files


def read_column(spec, column):
    if spec["kind"] == "arrow":
        import pyarrow as pa
        for path in parquet_files(spec):
            with pa.memory_map(str(path), "r") as stream:
                with pa.ipc.open_stream(stream) as reader:
                    yield reader.read_all().select([column])
    else:
        import pyarrow.parquet as pq
        for path in parquet_files(spec):
            yield pq.read_table(path, columns=[column])


def read_cifar10(spec):
    import numpy as np

    with (REPO / spec["path"]).open("rb") as stream:
        batch = pickle.load(stream, encoding="bytes")
    images = np.asarray(batch[b"data"], dtype=np.uint8)
    targets = batch[b"labels"]
    if images.shape != (10000, 3072) or len(targets) != 10000:
        raise ValueError("CIFAR-10 archived test batch shape differs")
    return images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), targets


def ferplus_targets(path):
    columns = ("neutral", "happiness", "surprise", "sadness", "anger",
               "disgust", "fear", "contempt", "unknown", "NF")
    model_labels = (5, 4, 7, 6, 0, 2, 3, 1)
    targets = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Usage"] != "PrivateTest":
                continue
            votes = [int(row[column]) for column in columns]
            votes = [vote if vote > 1 else 0 for vote in votes]
            best = max(range(len(votes)), key=votes.__getitem__)
            valid = best < len(model_labels) and 2 * votes[best] > sum(votes)
            targets.append(model_labels[best] if valid else None)
    return targets


def fer_csv_test(path):
    import numpy as np

    samples = {}
    partition_counts = Counter()
    emotion_counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            label = int(row["emotion"])
            partition_counts[row["Usage"]] += 1
            emotion_counts[label] += 1
            if row["Usage"] == "PrivateTest":
                values = np.asarray(row["pixels"].split(), dtype=np.int16)
                if values.size != 2304 or values.min() < 0 or values.max() > 255:
                    raise ValueError(f"Invalid FER2013 test pixels on row {i}")
                samples[f"fer{i:07d}"] = (label, values.astype(np.uint8).reshape(48, 48))
    if partition_counts != {"Training": 28709, "PublicTest": 3589, "PrivateTest": 3589} or [
        emotion_counts[i] for i in range(7)
    ] != [4953, 547, 5121, 8989, 6077, 4002, 6198]:
        raise ValueError("FER2013 split or class counts differ from the original archive")
    return samples


def rotated_imagenet_samples(data, spec, annotation):
    paths = sorted((REPO / "dataset/ImageNet-1K/val").glob("*.JPEG"))
    manifest = REPO / "dataset/imagenet-1k/hf_labels.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        verified = {re.sub(r"_n\d+\.JPEG$", ".JPEG", row["file_name"]): row["image_sha256"]
                    for row in csv.DictReader(stream)}
    if len(paths) != 50000 or {path.name for path in paths} != set(verified):
        raise ValueError("The previously verified ImageNet image IDs differ")
    rows = []
    for (path, (label, rotation)), truth in zip(
            product(paths, enumerate((0, 90, 180, 270))), data["samples"], strict=True):
        sid = f"{path.relative_to(REPO).as_posix()}#rotation={rotation}"
        if sid != truth["sample_id"] or label != truth["label"]:
            raise ValueError(f"Rotated ImageNet order or category differs: {sid}")
        rows.append((sid, label, (path, rotation), verified[path.name]))
    if len(rows) != spec["samples"]:
        raise ValueError("Unexpected rotated ImageNet coverage")
    return rows, data["categories"], {str(p.relative_to(REPO)): file_hash(p) for p in (annotation, manifest)}


def archived_inputs(spec):
    from pathlib import PurePosixPath
    input_spec = spec["input"]
    annotation = HELPERS / "a100_annotations.json"
    data = read(annotation)
    if input_spec["kind"] == "rotated_imagenet":
        return rotated_imagenet_samples(data, spec, annotation)
    cats = data["categories"]
    rows = []
    sources = [annotation]
    if spec["loader"] == "vit_h5":
        from vit_h5 import verify_deepfashion
        sources.extend(verify_deepfashion(REPO, MODEL / "weights" / spec["model_subdir"], data["samples"]))
    observed_pairs = {}
    if input_spec["kind"] in {"parquet", "arrow"}:
        import pyarrow as pa
        import pyarrow.parquet as pq
        files = parquet_files(input_spec)
        offsets = {}
        start = 0
        if input_spec.get("shard_local_ids"):
            for path in files:
                offsets[path.stem] = start
                start += pq.ParquetFile(path).metadata.num_rows
        columns = [input_spec.get("label_column", "label")]
        targets = pa.concat_tables(read_column(input_spec, columns[0]))[columns[0]].to_pylist()
        sources.extend(files)
        if input_spec.get("ferplus_private_test"):
            votes = REPO / input_spec["ferplus_private_test"]
            revised = ferplus_targets(votes)
            if len(revised) != len(targets) or sum(label is not None for label in revised) != spec["samples"]:
                raise ValueError("Local FER+ vote coverage differs from the archived evaluation")
            targets = revised
            sources.append(votes)
    if input_spec["kind"] == "cifar10":
        _, targets = read_cifar10(input_spec)
        sources.append(REPO / input_spec["path"])
    if input_spec["kind"] == "fer_csv":
        source = REPO / input_spec["path"]
        fer_test = fer_csv_test(source)
        if list(fer_test) != [sample["sample_id"] for sample in data["samples"]]:
            raise ValueError("FER2013 test rows differ in coverage or order")
        sources.append(source)
    if input_spec["kind"] == "spider":
        metadata = REPO / input_spec["metadata"]
        archive_path = REPO / input_spec["path"]
        records = [record for record in read(metadata) if record["split"] == "test"]
        class_to_id = {category["name"]: category["id"] for category in cats}
        with zipfile.ZipFile(archive_path) as archive:
            members = set(archive.namelist())
        for i, (record, sample) in enumerate(zip(records, data["samples"], strict=True)):
            if record["image_name"] != sample["sample_id"] or class_to_id[record["class"]] != sample["label"]:
                raise ValueError(f"The primary image or label differs at SPIDER test row {i}")
            names = {record["image_name"], *record["context_info"].values()}
            if len(record["context_info"]) != 24 or not names <= members:
                raise ValueError(f"Incomplete spatial context at SPIDER test row {i}")
        sources.extend((metadata, archive_path))
    if input_spec["kind"] == "zip":
        archive_path = REPO / input_spec["path"]
        with zipfile.ZipFile(archive_path) as archive:
            archive_members = set(archive.namelist())
        sources.append(archive_path)
        if input_spec.get("ordered_split"):
            split = REPO / input_spec["ordered_split"]
            sample_ids = [sample["sample_id"] for sample in data["samples"]]
            if split.read_text(encoding="utf-8").splitlines() != sample_ids:
                raise ValueError("Local test split and A100 sampling order differ")
            sources.append(split)
    for sample in data["samples"]:
        sid, label = sample["sample_id"], sample["label"]
        if input_spec["kind"] in {"parquet", "arrow", "cifar10"}:
            if input_spec.get("manifest_row_ids"):
                locator = int(sample["source_row"])
            elif input_spec.get("sequential_ids"):
                locator = int(sid.removeprefix("val-"))
            else:
                key, position = sid.rsplit(":", 1)
                locator = int(position) + (offsets[key] if input_spec.get("shard_local_ids") else 0)
            expected_label = targets[locator]
            mapping = input_spec.get("label_mapping")
            if mapping is not None:
                expected_label = mapping[str(expected_label)]
            if input_spec.get("verify_archived_label_mapping"):
                prior = observed_pairs.setdefault(expected_label, label)
                if prior != label:
                    raise ValueError(f"Inconsistent archived label mapping: {sid}")
                expected_label = prior
            if expected_label != label:
                raise ValueError(f"A100 label differs from local parquet data: {sid}")
        elif input_spec["kind"] == "spider":
            locator = records[sample["source_index"]]
        elif input_spec["kind"] == "fer_csv":
            expected_label, locator = fer_test[sid]
            if expected_label != label:
                raise ValueError(f"FER2013 label differs: {sid}")
        else:
            asset = sample.get("asset", sid)
            if input_spec.get("a100_absolute_ids") and "/dataset/" in sid:
                asset = "dataset/" + sid.split("/dataset/", 1)[1]
            path = PurePosixPath(asset)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid source sample: {sid}")
            if input_spec["kind"] == "zip":
                locator = input_spec.get("member_prefix", "") + sid
                if locator not in archive_members:
                    raise FileNotFoundError(sid)
                prefixes = input_spec.get("basename_labels")
                if prefixes:
                    basename = locator.replace("\\", "/").rsplit("/", 1)[-1].lower()
                    if not any(basename.startswith(prefix) and expected == label
                               for prefix, expected in prefixes.items()):
                        raise ValueError(f"The archive label differs: {sid}")
            else:
                if input_spec.get("relative_asset_ids"):
                    locator = REPO / input_spec["path"] / (asset + input_spec.get("suffix", ""))
                else:
                    if not asset.startswith("dataset/"):
                        raise ValueError(f"Expected repository-relative sample path: {sid}")
                    locator = REPO / asset
                if locator.resolve() != locator or not locator.is_relative_to(REPO / "dataset") or not locator.is_file():
                    raise FileNotFoundError(sid)
        rows.append((sid, label, locator, sample.get("image_sha256")))
    if len(rows) != spec["samples"] or len({row[0] for row in rows}) != len(rows):
        raise ValueError("A100 sample scope is incomplete")
    evidence = {str(path.relative_to(REPO)): file_hash(path) for path in sources}
    for relative, digest in input_spec.get("source_sha256", {}).items():
        if evidence.get(relative) != digest:
            raise ValueError(f"Input checksum differs from the A100 archive: {relative}")
    return rows, cats, evidence


def indexed_inputs(spec):
    from bisect import bisect_right
    from itertools import accumulate

    input_spec = spec["input"]
    index = HELPERS / "a100_index.jsonl"
    if file_hash(index) != input_spec["sha256"]:
        raise ValueError("The fixed A100 index checksum differs")
    categories = input_spec["categories"]
    rows = []
    containers = set()
    parquet_offsets = {}

    def remap(value):
        if "/dataset/" not in value:
            raise ValueError(f"Unexpected A100 sample source: {value}")
        path = REPO / "dataset" / value.split("/dataset/", 1)[1]
        if path.resolve() != path or not path.is_relative_to(REPO / "dataset") or not path.is_file():
            raise FileNotFoundError(path)
        return str(path.relative_to(REPO))

    with index.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["target"] is None:
                raise ValueError("The selected A100 index lacks ground truth")
            kind = next((key for key in ("path", "archive", "parquet", "fashion_idx", "fer_pickle") if key in item), None)
            if not kind:
                raise ValueError(f"Unsupported indexed asset: {item['id']}")
            path = remap(item[kind])
            if kind == "parquet":
                group, offset, column = item["group"], item["offset"], item.get("image_column", "image")
                # The ImageIN archive records a shard-wide row number for loaded_image.
                if item.get("absolute_offset") or column == "loaded_image":
                    if path not in parquet_offsets:
                        import pyarrow.parquet as pq
                        metadata = pq.ParquetFile(REPO / path).metadata
                        parquet_offsets[path] = tuple(accumulate(metadata.row_group(i).num_rows
                                                                  for i in range(metadata.num_row_groups)))
                    boundaries = parquet_offsets[path]
                    if not 0 <= offset < boundaries[-1]:
                        raise ValueError(f"Invalid Parquet shard row: {item['id']}")
                    group = bisect_right(boundaries, offset)
                    offset -= boundaries[group - 1] if group else 0
                details = (group, offset, column)
            elif kind == "archive":
                details = (item["member"], item.get("inner_archive"), item.get("crc32"))
            elif kind in {"fashion_idx", "fer_pickle"}:
                details = item["offset"]
            else:
                details = None
            if kind != "path":
                containers.add(path)
            rows.append((str(item["id"]), item["target"], (kind, path, details), item.get("sha256")))
    if len(rows) != spec["samples"] or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Frozen A100 sample coverage differs")
    evidence = {str(index.relative_to(REPO)): input_spec["sha256"]}
    evidence.update({path: file_hash(REPO / path) for path in sorted(containers)})
    return rows, categories, evidence


def inputs(spec):
    if "input" in spec:
        if spec["input"]["kind"] == "indexed":
            return indexed_inputs(spec)
        if spec["input"]["kind"] != "imagenet_a100_order":
            return archived_inputs(spec)
    dataset = REPO / "dataset"
    root = dataset / "ImageNet-1K"
    mapping = root / "LOC_synset_mapping.txt"
    labels = root / "LOC_val_solution.csv"
    verified = dataset / "imagenet-1k/hf_labels.csv"
    with mapping.open(encoding="utf-8") as source:
        taxonomy = [line.split(maxsplit=1) for line in source if line.strip()]
    classes = {wnid: i for i, (wnid, _) in enumerate(taxonomy)}
    with labels.open(encoding="utf-8-sig", newline="") as source:
        gt = {r["ImageId"]: classes[r["PredictionString"].split()[0]] for r in csv.DictReader(source)}
    with verified.open(encoding="utf-8", newline="") as source:
        digests = {}
        for r in csv.DictReader(source):
            match = re.fullmatch(r"(ILSVRC2012_val_\d{8})(?:_n\d+)?\.JPEG", r["file_name"])
            if not match or match[1] in digests:
                raise ValueError("Verified ImageNet image IDs are not unique")
            digests[match[1]] = r["image_sha256"]
    files = sorted((root / "val").glob("*.JPEG"))
    ids = [path.stem for path in files]
    if (len(classes) != 1000 or len(files) != spec["samples"] or
            set(ids) != set(gt) or set(ids) != set(digests)):
        raise ValueError("The ImageNet image or label scope differs from the archived run")
    rows = [(path.stem, gt[path.stem], path, digests[path.stem]) for path in files]
    cats = [{"id": i, "name": name.strip(), "wnid": wnid}
            for i, (wnid, name) in enumerate(taxonomy)]
    evidence = {str(path.relative_to(REPO)): file_hash(path) for path in (mapping, labels, verified)}
    if spec.get("input", {}).get("kind") == "imagenet_a100_order":
        annotation = HELPERS / "a100_annotations.json"
        fixed = read(annotation)["samples"]
        by_id = {row[0]: row for row in rows}
        if len(fixed) != len(by_id) or {x["sample_id"] for x in fixed} != set(by_id):
            raise ValueError("A100 ImageNet sample coverage differs")
        rows = [by_id[item["sample_id"]] for item in fixed]
        if any(row[1] != item["label"] for row, item in zip(rows, fixed, strict=True)):
            raise ValueError("A100 ImageNet label mapping differs")
        evidence[str(annotation.relative_to(REPO))] = file_hash(annotation)
    return rows, cats, evidence


def load_model(spec, classes):
    import torch
    import transformers as hf

    weights = MODEL / "weights" / spec["model_subdir"]
    if spec["loader"] == "sumsub":
        from midjourney200M import Model200M
        from torchvision.transforms import Compose, Normalize, Resize, ToTensor

        model = Model200M()
        model.load_state_dict(torch.load(weights / "midjourney200M.pt", map_location="cpu", weights_only=True), strict=True)
        transform = Compose([Resize((640, 640)), ToTensor(), Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        def forward_sumsub(pixels):
            return model.forward(pixels)

        return model, forward_sumsub, transform, str(transform)
    if spec["loader"] == "multitask_clip":
        from multitask_clip import build_model
        return build_model(weights, {"age": classes, **{n: len(c) for n, c in spec["auxiliary_heads"].items()}})
    if spec["loader"] == "bombek":
        from bombek import load_model as load_bombek
        return load_bombek(weights)
    if spec["loader"] == "enot_resnet":
        from argparse import Namespace
        from torchvision.models.resnet import Bottleneck, ResNet
        from torchvision.transforms import (CenterCrop, Compose, ConvertImageDtype, InterpolationMode,
                                            Normalize, PILToTensor, Resize)
        nn = torch.nn
        allowed = [ResNet, Bottleneck, Namespace, nn.Sequential, nn.Conv2d, nn.BatchNorm2d,
                   nn.ReLU, nn.Linear, nn.MaxPool2d, nn.AdaptiveAvgPool2d]
        with torch.serialization.safe_globals(allowed):
            payload = torch.load(weights / spec["checkpoint"], map_location="cpu", weights_only=True)
        model = payload["model_ckpt"]
        if type(model) is not ResNet or model.fc.out_features != classes:
            raise ValueError("Unexpected ENOT checkpoint architecture or output labels")
        if "model_ema" in payload:
            state = {key.replace("module.", ""): value for key, value in payload["model_ema"].items()
                     if "module." in key}
            model.load_state_dict(state, strict=True)
        transform = Compose([Resize(256, interpolation=InterpolationMode.BILINEAR), CenterCrop(224),
                             PILToTensor(), ConvertImageDtype(torch.float32),
                             Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        return model, model, transform, str(transform)
    if spec["loader"] == "cifar10_resnet18":
        from torchvision.models import resnet18
        from torchvision.transforms import Compose, Normalize, ToTensor
        model = resnet18(num_classes=10)
        model.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()
        state = torch.load(weights / spec["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        transform = Compose([ToTensor(), Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])])
        return model, model, transform, str(transform)
    if spec["loader"] == "mamba":
        from mambavision_local.modeling_mambavision import MambaVisionModelForImageClassification
        from timm.data import create_transform
        model, info = MambaVisionModelForImageClassification.from_pretrained(
            weights, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Archived MambaVision weights differ: {info}")
        size = spec["mamba_size"]
        transform = create_transform(input_size=(3, size, size), is_training=False,
                                     mean=tuple(model.config.mean), std=tuple(model.config.std),
                                     crop_mode=model.config.crop_mode, crop_pct=model.config.crop_pct)

        def forward_mamba(pixels):
            result = model(pixels)
            return result["logits"] if isinstance(result, dict) else result.logits

        return model, forward_mamba, transform, str(transform)
    if spec["loader"] == "timm":
        import timm
        from timm.data import create_transform, resolve_model_data_config
        if "timm_model_source" in spec:
            from importlib.util import module_from_spec, spec_from_file_location
            source = HELPERS / spec["timm_model_source"]
            if file_hash(source) != spec["timm_model_sha256"]:
                raise ValueError("The archived timm implementation does not match the approved source")
            module_spec = spec_from_file_location("timm.models.csatv2", source)
            module = module_from_spec(module_spec)
            sys.modules[module_spec.name] = module
            module_spec.loader.exec_module(module)
        with torch.device("cpu"):
            options = {"pretrained": False, "num_classes": classes}
            checkpoint = weights / spec["checkpoint"]
            if spec.get("legacy_swin_buffers"):
                from timm.models import load_state_dict
                model = timm.create_model(spec["architecture"], **options)
                state = load_state_dict(str(checkpoint))
                expected = model.state_dict()
                state = {key: value for key, value in state.items()
                         if key in expected or not key.endswith((".attn.relative_position_index", ".attn_mask"))}
                model.load_state_dict(state, strict=True)
            else:
                model = timm.create_model(spec["architecture"], checkpoint_path=str(checkpoint), **options)
        preprocess = resolve_model_data_config(model)
        preprocess.update(spec.get("timm_data_config", {}))
        preprocess["input_size"] = tuple(preprocess["input_size"])
        if spec.get("timm_resize_direct"):
            from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor
            transform = Compose([Resize(preprocess["input_size"][1:], interpolation=InterpolationMode.BILINEAR),
                                 ToTensor(), Normalize(preprocess["mean"], preprocess["std"])])
        else:
            transform = create_transform(**preprocess, is_training=False)
        return model, model, transform, str(transform)
    if spec["loader"] == "vit_h5":
        from vit_h5 import load_tensorflow_h5_as_pytorch
        config = hf.AutoConfig.from_pretrained(weights, local_files_only=True)
        model = load_tensorflow_h5_as_pytorch(config, weights)
        info = {}
    else:
        model_class = getattr(hf, spec["loader"])
        kwargs = {"local_files_only": True, "output_loading_info": True}
        if spec.get("archived_model_code"):
            kwargs["trust_remote_code"] = True
        if spec.get("eager_attention"):
            kwargs["attn_implementation"] = "eager"
        if spec.get("safetensors_only"):
            kwargs["use_safetensors"] = True
        elif spec.get("bin_only"):
            kwargs["use_safetensors"] = False
        if spec.get("corrected_config"):
            corrected = HELPERS / "config.corrected_labels.json"
            if file_hash(corrected) != spec["corrected_config"]:
                raise ValueError("Corrected BEiT configuration hash mismatch")
            kwargs["config"] = hf.AutoConfig.from_pretrained(corrected, local_files_only=True)
        model, info = model_class.from_pretrained(weights, **kwargs)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint keys differ: {info}")
    output_count = len(model.config.class_names) if spec.get("archived_model_code") else model.config.num_labels
    if output_count != spec.get("checkpoint_classes", classes):
        raise ValueError("The checkpoint output size differs from the A100 categories")
    if spec["processor"] == "deit_tiny_a100":
        from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor
        transform = Compose([Resize(256, interpolation=InterpolationMode.BICUBIC), CenterCrop(224),
                             ToTensor(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        process_config = str(transform)
    elif spec["processor"] == "cynthia_keras_crop":
        from cynthia_preprocess import prepare_image

        def transform(image):
            return torch.from_numpy(prepare_image(image).copy())

        process_config = "Archived Keras CenterCrop equivalent: RGB 96 to 224 half-pixel bilinear, [-1,1], native transpose"
    elif spec["processor"] == "dima_resize":
        from torchvision.transforms import Compose, Normalize, Resize, ToTensor
        processor = hf.ViTImageProcessor.from_pretrained(weights, local_files_only=True)
        size = processor.size["height"]
        transform = Compose([Resize((size, size)), ToTensor(), Normalize(processor.image_mean, processor.image_std)])
        process_config = str(transform)
    elif spec["processor"] == "mnist_gray":
        from torchvision.transforms import Compose, Normalize, ToTensor
        transform = Compose([ToTensor(), Normalize([0.45], [0.22])])
        process_config = str(transform)
    elif spec["processor"] == "gyroscope":
        from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
        transform = Compose([Resize(256), CenterCrop(224), ToTensor(),
                             Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        process_config = str(transform)
    else:
        processor_class = getattr(hf, spec["processor"])
        if spec.get("processor_init") == "defaults":
            processor = processor_class(**spec.get("processor_kwargs", {}))
        else:
            processor = processor_class.from_pretrained(
                weights, local_files_only=True, use_fast=spec.get("use_fast", False))

        def transform(image):
            if spec.get("grayscale_channels_last"):
                import numpy as np
                image = np.asarray(image, dtype=np.uint8)[..., None]
            result = processor(images=image, return_tensors="pt", **spec.get("processor_options", {}))
            if spec.get("complete_processor_inputs"):
                return {name: value[0] for name, value in result.items()}
            return result["pixel_values"][0]

        process_config = processor.to_dict()

    def forward(pixels):
        return model(**pixels).logits if isinstance(pixels, dict) else model(pixel_values=pixels).logits

    return model, forward, transform, process_config


def auxiliary_truth(spec, rows):
    import pyarrow as pa

    targets = {}
    for task, categories in spec["auxiliary_heads"].items():
        local = pa.concat_tables(read_column(spec["input"], task))[task].to_pylist()
        canonical = [row["name"] for row in categories]
        raw_names = spec["attribute_label_orders"][task]
        expected = [canonical.index(raw_names[label]) for label in local]
        archive = read(HELPERS / f"a100_annotations_{task}.json")
        expected_rows = [(row[0], label) for row, label in zip(rows, expected, strict=True)]
        if archive["categories"] != categories or [(r["sample_id"], r["label"]) for r in archive["samples"]] != expected_rows:
            raise ValueError(f"The A100 FairFace {task} annotations differ from local labels")
        targets[task] = dict(expected_rows)
    return targets


def thread_batches(dataset, batch, workers):
    from torch.utils.data import default_collate
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(dataset), batch):
            yield default_collate(list(pool.map(dataset.__getitem__, range(start, min(start + batch, len(dataset))))))


def evaluate(spec, args, output, summary, log):
    from importlib.metadata import version
    import torch
    import torch_musa
    from torch.utils.data import DataLoader, default_collate

    torch.set_num_threads(spec.get("cpu_threads", 1))
    torch.set_num_interop_threads(1)
    musa = torch.musa
    devices = [i for i in range(musa.device_count()) if "S5000" in musa.get_device_name(i)]
    if not devices:
        raise RuntimeError("MTT S5000 is unavailable")
    index = args.device if args.device is not None else max(devices, key=lambda i: musa.mem_get_info(i)[0])
    if index not in devices:
        raise ValueError(f"Invalid S5000 device {index}")
    musa.set_device(index)
    device = torch.device(f"musa:{index}")
    torch.backends.musa.matmul.allow_tf32 = spec.get("matmul_allow_tf32", False)
    torch.backends.mudnn.allow_tf32 = spec.get("convolution_allow_tf32", False)
    if hasattr(torch.backends.mudnn, "benchmark"):
        torch.backends.mudnn.benchmark = spec["cudnn_benchmark"]
    if "convolution_deterministic" in spec and hasattr(torch.backends.mudnn, "deterministic"):
        torch.backends.mudnn.deterministic = spec["convolution_deterministic"]
    manifest = MODEL / "weights/a100_weights.sha256"
    weight_hashes = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        entry = MODEL / "weights" / relative
        if entry.resolve() != entry or not entry.is_relative_to(MODEL / "weights") or file_hash(entry) != digest:
            raise ValueError(f"Weight integrity check failed: {relative}")
        weight_hashes[relative] = digest
    rows, categories, data_hashes = inputs(spec)
    other_targets = auxiliary_truth(spec, rows) if spec.get("auxiliary_heads") else {}
    classes = len(categories)
    batch = spec["batch_size"]
    if args.smoke:
        rows = [row for row in rows if row[1] >= 0][:batch]
    model, native_forward, transform, preprocess = load_model(spec, classes)
    precision = spec.get("precision", "FP32")
    amp_dtype = {"amp_bf16": torch.bfloat16, "amp_fp16": torch.float16}.get(precision)

    def forward(pixels):
        with torch.autocast("musa", dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            return native_forward(pixels)

    binary_logit = spec["loader"] == "bombek"
    if binary_logit:
        model.eval().to(device=device)
        expected_dtypes = {torch.bfloat16, torch.float32}
    else:
        model.eval().to(device=device, dtype=torch.float32)
        expected_dtypes = {torch.float32}
    if any(p.device != device or p.dtype not in expected_dtypes for p in model.parameters()):
        raise RuntimeError("Model device or parameter dtype differs from the archive")
    settings = {"dtype": str(amp_dtype).removeprefix("torch.") + " autocast" if amp_dtype else "float32",
                "amp_enabled": amp_dtype is not None,
                "attention": getattr(getattr(model, "config", None), "_attn_implementation", None),
                "execution": "eager", "batch_size": batch, "workers": spec["workers"],
                "warmup_batches": spec["warmup"], "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": 1,
                "mudnn_benchmark": getattr(torch.backends.mudnn, "benchmark", None), "preprocess": preprocess}
    settings["preprocessing_workers_kind"] = spec.get("preproc_pool", "dataloader")
    settings["matmul_allow_tf32"] = torch.backends.musa.matmul.allow_tf32
    settings["mudnn_allow_tf32"] = torch.backends.mudnn.allow_tf32
    settings["tf32_enabled"] = settings["matmul_allow_tf32"] or settings["mudnn_allow_tf32"]
    settings["mudnn_deterministic"] = getattr(torch.backends.mudnn, "deterministic", None)
    settings["parameter_dtypes"] = sorted({str(parameter.dtype) for parameter in model.parameters()})
    library_names = ["torch", "torch-musa", "transformers", "torchvision", "timm", "Pillow"]
    if spec["loader"] == "vit_h5":
        library_names.append("h5py")
    if spec.get("input", {}).get("kind") in {"parquet", "arrow", "indexed"}:
        library_names.append("pyarrow")
    execution = {"device": str(device), "gpu": musa.get_device_name(index), "host": socket.gethostname(),
                 "python": sys.version.split()[0], "python_executable": sys.executable,
                 "versions": {n: version(n) for n in library_names}}
    summary.update(execution=execution, settings=settings, weights_sha256=weight_hashes,
                   dataset={"name": spec.get("dataset", "ImageNet-1K validation"),
                            "root": spec.get("input", {}).get("path", "dataset/ImageNet-1K"),
                            "selected_count": len(rows), "sources_sha256": data_hashes},
                   baseline=spec["baseline"])
    write(output / "summary.json", summary)
    log(f"{execution['gpu']} {device} | batch={batch} workers={spec['workers']} warmup={spec['warmup']} | {len(rows)} images")
    dataset = Images(rows, transform, spec.get("input", {"kind": "folder"}))
    if spec.get("load_truncated_images"):
        from PIL import ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
    output_indices = spec.get("output_label_map")
    if output_indices is not None:
        if len(output_indices) != classes or len(set(output_indices)) != classes or not all(
                0 <= value < spec.get("checkpoint_classes", classes) for value in output_indices):
            raise ValueError("The A100 output mapping must uniquely select the evaluation classes")
        output_indices = torch.tensor(output_indices, device=device, dtype=torch.long)
    output_groups = spec.get("output_label_groups")
    if output_groups is not None:
        members = [member for group in output_groups for member in group]
        if len(output_groups) != classes or sorted(members) != list(range(spec["checkpoint_classes"])):
            raise ValueError("The A100 class groups do not cover each archived output exactly once")
        output_groups = [torch.tensor(group, device=device, dtype=torch.long) for group in output_groups]
    category_ids = torch.tensor([category["id"] for category in categories], dtype=torch.long)
    prediction_ids = category_ids
    if spec.get("prediction_output_map"):
        mapping = spec["prediction_output_map"]
        if (len(mapping) != spec.get("checkpoint_classes", classes) or set(mapping) != set(category_ids.tolist())
                or spec.get("rank_count") != 1 or output_indices is not None or output_groups is not None):
            raise ValueError("Invalid post-argmax label mapping")
        prediction_ids = torch.tensor(mapping, dtype=torch.long)
    def to_device(values):
        if isinstance(values, dict):
            return {k: v.to(device, non_blocking=True) for k, v in values.items()}
        return values.to(device, non_blocking=True)

    # The original warmed up with the first image repeated across a full batch.
    if spec["warmup"]:
        with torch.inference_mode():
            strategy = spec.get("warmup_strategy")
            if strategy == "first_batches":
                for step in range(spec["warmup"]):
                    start = step * batch % len(dataset)
                    example_count = min(batch, len(dataset) - start)
                    example = to_device(default_collate([dataset[i][3] for i in range(start, start + example_count)]))
                    warmup = forward(example)
            elif strategy == "first_real_batch":
                example_count = min(batch, len(dataset))
                example = to_device(default_collate([dataset[i][3] for i in range(example_count)]))
            elif strategy == "random_tensor":
                generator = torch.Generator().manual_seed(0)
                example_count = batch
                input_size = spec["timm_data_config"]["input_size"]
                example = torch.randn((batch, *input_size), generator=generator).to(device)
            else:
                example_count = batch
                example = dataset[0][3].unsqueeze(0).repeat(batch, 1, 1, 1).to(device)
            if strategy != "first_batches":
                for _ in range(spec["warmup"]):
                    warmup = forward(example)
            musa.synchronize(index)
            if other_targets:
                for task, values in warmup.items():
                    if values.shape != (example_count, len(spec["auxiliary_heads"].get(task, categories))) or not torch.isfinite(values).all().item():
                        raise ValueError(f"Invalid warmup logits for {task}")
                warmup = warmup["age"]
            warmup_shape = (example_count,) if binary_logit else (example_count, spec.get("checkpoint_classes", classes))
            if warmup.shape != warmup_shape or not torch.isfinite(warmup).all().item():
                raise ValueError("Warmup logits are invalid")
            del example, warmup
    if dataset.archive is not None:
        dataset.archive.close()
        dataset.archive = None
    if isinstance(dataset.container, zipfile.ZipFile):
        dataset.container.close()
        dataset.container = dataset.payload = dataset.container_key = None
    for archive in dataset.archives.values():
        archive.close()
    dataset.archives.clear()
    if spec.get("preproc_pool") == "threads":
        dataset[0]  # Initialize the shared immutable Arrow buffers before starting workers.
        loader = thread_batches(dataset, batch, spec["workers"])
    else:
        loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=spec["workers"],
                            pin_memory=True, persistent_workers=spec["workers"] > 0)
    predictions, annotations = [], []
    other_predictions = {task: [] for task in other_targets}
    rank_count = min(spec.get("rank_count", 5), classes)
    seconds = event_ms = 0.0
    event_start, event_end = musa.Event(enable_timing=True), musa.Event(enable_timing=True)
    usage_start = time.perf_counter()
    from contextlib import ExitStack

    with torch.inference_mode(), ExitStack() as streams:
        table = streams.enter_context((output / "samples.csv").open("w", encoding="utf-8", newline=""))
        raw_predictions = (streams.enter_context((output / "raw_predictions.jsonl").open("w", encoding="utf-8"))
                           if spec.get("save_raw_logits") else None)
        writer = csv.writer(table)
        writer.writerow(("sample_id", "label", "sha256"))
        for step, (ids, targets, digests, pixels) in enumerate(loader, 1):
            pixels = to_device(pixels)
            if spec.get("forward_labels"):
                pixels["labels"] = targets.to(device, non_blocking=True)
            musa.synchronize(index)
            tick = time.perf_counter()
            event_start.record()
            logits = forward(pixels)
            event_end.record()
            musa.synchronize(index)
            seconds += time.perf_counter() - tick
            event_ms += event_start.elapsed_time(event_end)
            if other_targets:
                for task, pending in other_predictions.items():
                    matrix = logits[task]
                    if matrix.shape != (len(ids), len(spec["auxiliary_heads"][task])) or not torch.isfinite(matrix).all().item():
                        raise ValueError(f"Invalid logits for {task}")
                    maxima, ranked = matrix.max(dim=1)
                    pending.extend(dict(sample_id=sid, prediction=label, topk=[label], scores=[score])
                                   for sid, label, score in zip(ids, ranked.tolist(), maxima.tolist(), strict=True))
                logits = logits["age"]
            expected_shape = (len(ids),) if binary_logit else (len(ids), spec.get("checkpoint_classes", classes))
            if logits.shape != expected_shape or not torch.isfinite(logits).all().item():
                raise ValueError("Invalid full-run logits")
            if raw_predictions is not None:
                for sid, values in zip(ids, logits.cpu().tolist(), strict=True):
                    raw_predictions.write(json.dumps({"sample_id": sid, "raw_prediction_model_id":
                                                       max(range(len(values)), key=values.__getitem__),
                                                       "logits": values}) + "\n")
            aligned = logits.index_select(1, output_indices) if output_indices is not None else logits
            if spec["loader"] == "sumsub":
                aligned = logits.flip(1)  # The archived publisher pipeline assigns column 1 to label 0.
            if output_groups is not None:
                aligned = torch.stack([logits.float().index_select(1, group).logsumexp(dim=1)
                                       for group in output_groups], dim=1)
            scores = aligned.softmax(dim=1) if spec.get("rank_softmax") else aligned
            if binary_logit:
                fake = logits.sigmoid().float()
                ids_top = fake.ge(0.5).long().unsqueeze(1)
                values = torch.where(ids_top.squeeze(1).bool(), fake, 1 - fake).unsqueeze(1)
            elif spec.get("rank_stable"):
                scores = scores.cpu()
                ids_top = scores.argsort(dim=1, descending=True, stable=True)[:, :rank_count]
                values = scores.gather(1, ids_top)
            elif rank_count == 1:
                values, ids_top = scores.max(dim=1, keepdim=True)
            else:
                values, ids_top = scores.topk(rank_count, dim=1)
            for sid, target, digest, ranking, score in zip(
                    ids, targets.tolist(), digests, prediction_ids[ids_top.cpu()].tolist(), values.cpu().tolist()):
                if (sid, target) != rows[len(predictions)][:2]:
                    raise ValueError("The inference input order changed")
                annotations.append(dict(sample_id=sid, label=target, image_sha256=digest))
                predictions.append(dict(sample_id=sid, prediction=ranking[0], topk=ranking, scores=score))
                writer.writerow((sid, target if target >= 0 else "", digest))
            if step == 1 or step % 25 == 0 or len(predictions) == len(rows):
                summary["evaluated_count"] = len(predictions)
                write(output / "summary.json", summary)
                log(f"Progress {len(predictions)}/{len(rows)}")
    if len(predictions) != len(rows) or step != math.ceil(len(rows) / batch):
        raise ValueError("Incomplete prediction and timing coverage")
    timing = {"forward_seconds": seconds, "forward_ms_per_image": 1000 * seconds / len(rows),
              "musa_event_ms_per_image": event_ms / len(rows), "timed_images": len(rows), "measured_batches": step,
              "wall_seconds": time.perf_counter() - usage_start,
              "scope": "Synchronized MUSA forward; warmup, transfers, data loading and postprocessing excluded"}
    summary["timing"] = timing
    if rank_count == 3:
        summary["top3_accuracy"] = sum(
            target["label"] in prediction["topk"]
            for target, prediction in zip(annotations, predictions, strict=True)
        ) / len(annotations)
    if "scored_samples" in spec:
        if other_targets:
            raise ValueError("Subset scoring does not support auxiliary heads")
        eligible = [idx for idx, row in enumerate(annotations) if row["label"] >= 0]
        if len(eligible) != (len(rows) if args.smoke else spec["scored_samples"]):
            raise ValueError("The archived public scoring subset changed")
        if not args.smoke:
            write(output / "full_inference_predictions.json", {"predictions": predictions})
        annotations = [annotations[idx] for idx in eligible]
        predictions = [predictions[idx] for idx in eligible]
        summary["dataset"]["scored_count"] = len(eligible)
    bundle = "standardized_classification"
    bundles = [bundle]
    meta = {"model": {"model_id": spec["model_id"]}, "dataset": summary["dataset"], "timing": timing,
            "native_execution": [dict(execution, settings=settings)], "source": {"weights_sha256": weight_hashes},
            "a100_baseline": spec["baseline"],
            "qualification": "smoke" if args.smoke else spec.get("qualification", "full_a100_eval_split")}
    schema = "model-eval/classification-annotations/v1"
    publish(output / bundle, {"schema": schema, "categories": categories, "samples": annotations}, predictions,
            {**meta, "attribute": "age"} if other_targets else meta)
    for task, results in other_predictions.items():
        derived = [dict(sample, label=other_targets[task][sample["sample_id"]]) for sample in annotations]
        auxiliary_bundle = f"{bundle}_{task}"
        publish(output / auxiliary_bundle, {"schema": schema, "categories": spec["auxiliary_heads"][task], "samples": derived},
                results, {**meta, "attribute": task})
        bundles.append(auxiliary_bundle)
    write(output / "inference_output.json", {"state": "completed", "task": "classification", "bundles": bundles})
    log(f"Completed {len(rows)} images | synchronized {timing['forward_ms_per_image']:.4f} ms/image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int)
    parser.add_argument("--output-dir", type=Path,
                        help="New output directory; defaults to run_001 for the first full run")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = (args.output_dir or MODEL / "result/run_001").absolute()
    if args.output_dir is None and args.smoke:
        output = output.with_name(f"smoke_s5000_{time.time_ns()}_{os.getpid()}")
    tmp = (args.smoke and output.parent.parent == Path("/tmp")
           and output.parent.name.startswith("wx-classification-gaoyonghan-"))
    if output.resolve() != output or (output.parent != MODEL / "result" and not tmp):
        parser.error("Use a new run directory under this model's result/")
    spec = read(HELPERS / "spec.json")
    try:
        output.mkdir(exist_ok=False)
    except FileExistsError:
        if args.output_dir is not None or args.smoke:
            raise
        output = output.with_name(f"full_s5000_{time.time_ns()}_{os.getpid()}")
        output.mkdir(exist_ok=False)
    print(f"Output directory: {output}", flush=True)
    summary = {"status": "running", "model_id": spec["model_id"], "scope": "smoke" if args.smoke else "full",
               "started_at": now(), "evaluated_count": 0}
    write(output / "summary.json", summary)
    with (output / "run.log").open("w", encoding="utf-8", buffering=1) as stream:
        def log(message):
            line = f"[{now()}] {message}"
            print(line, flush=True)
            print(line, file=stream)

        try:
            shutil.copytree(HELPERS, output / "source", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(Path(__file__), output / "source/inference.py")
            evaluate(spec, args, output, summary, log)
            summary["status"] = "completed"
        except BaseException as error:
            summary.update(status="failed", error=f"{type(error).__name__}: {error}")
            log(traceback.format_exc())
            raise
        finally:
            summary["finished_at"] = now()
            write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
