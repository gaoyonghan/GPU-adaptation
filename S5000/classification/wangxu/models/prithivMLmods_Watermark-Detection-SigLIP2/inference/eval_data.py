"""Build ordered records from the verified classification test splits."""

from collections import Counter
import csv
import io
import json
from pathlib import Path
import pickle
from zipfile import ZipFile

from classification import file_hash

IMAGENET_FILES = {
    "hf_labels.csv": "f7736117da2825dc0c721dcd41b28d8ea0dccd045acf7b9eb85c0c510748d0b5",
    "imagenet1k_synsets.txt": "70002b0ff5de60a3a17a82dbfcff291931f96225ddf941ad2e182fc39e183d15",
}
FAIRFACE_SHA = "84872ed6677728e503cef760ae012a49a7c643144313fce2d03fe660a0ebc437"
FACE_FILES = {
    "data/test-00000-of-00002.parquet": "0a967c715aad66a5d46cea3f498e0ffd8e2d7ba6316e774b19815556dba76537",
    "data/test-00001-of-00002.parquet": "919716bbf3ad227edc5231f22521154495785ebf573fc259ff2d6188b258f8c3",
}
ISIC_LABELS = {
    "MEL": "melanoma", "NV": "melanocytic_nevi", "BCC": "basal_cell_carcinoma",
    "AKIEC": "actinic_keratoses", "BKL": "benign_keratosis-like_lesions",
    "DF": "dermatofibroma", "VASC": "vascular_lesions",
}
RVL_LABELS = (
    "letter", "form", "email", "handwritten", "advertisement", "scientific report",
    "scientific publication", "specification", "file folder", "news article", "budget",
    "invoice", "presentation", "questionnaire", "resume", "memo",
)


def direct(path):
    if not path.exists() or path.resolve() != path:
        raise ValueError(f"Missing input or indirect path: {path}")
    return path


def hashes(root, manifest):
    confirmed = {}
    for name, expected in manifest.items():
        reported = file_hash(direct(root / name))
        if expected and reported != expected:
            raise ValueError(f"Input checksum differs: {name}")
        confirmed[name] = reported
    return confirmed


def imagenet(folder, labels):
    confirmed = hashes(folder, IMAGENET_FILES)
    synsets = (folder / "imagenet1k_synsets.txt").read_text().splitlines()
    if len(synsets) != 1000 or len(set(synsets)) != len(synsets) or len(labels) != 1000:
        raise ValueError("ImageNet must contain exactly 1000 unique classes")
    mapping = {wnid: i for i, wnid in enumerate(synsets)}
    with (folder / "hf_labels.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    values = []
    for row in rows:
        name, category = row["file_name"], int(row["class_id"])
        if Path(name).name != name or mapping[row["wnid"]] != category:
            raise ValueError(f"Invalid ImageNet index row: {name}")
        values.append((name, category, folder / "val" / name, row["image_sha256"]))
    if Counter(x[1] for x in values) != {i: 50 for i in range(1000)}:
        raise ValueError("ImageNet class sample counts differ")
    return values, confirmed


class PlainDataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f"Unexpected serialized object: {module}.{name}")


def fairface(folder, labels):
    confirmed = hashes(folder, {"val.pt": FAIRFACE_SHA})
    mapping = {v.casefold(): k for k, v in labels.items()}
    if set(mapping) != {"male", "female"}:
        raise ValueError("The checkpoint does not provide female/male output labels")
    with (folder / "val.pt").open("rb") as stream:
        raw = PlainDataUnpickler(stream).load()
    return [(str(r["_id"]), mapping[r["gender"].casefold()], r["img_bytes"], None)
            for r in raw], confirmed


def parquet_rows(folder, files):
    import pyarrow.parquet as pq

    for name in sorted(files):
        source = pq.ParquetFile(folder / name)
        metadata = source.schema_arrow.metadata or {}
        class_names = None
        if b"huggingface" in metadata:
            features = json.loads(metadata[b"huggingface"])["info"]["features"]
            class_names = features["label"].get("names")
        index = 0
        for batch in source.iter_batches(columns=["image", "label"], batch_size=192):
            images = batch.column(0)
            for row, target in enumerate(batch.column(1).to_pylist()):
                image = images[row].as_py()
                if not image.get("bytes"):
                    raise ValueError(f"Missing image in {name}:{index}")
                yield f"{Path(name).name}:{index:05d}", image.get("path"), target, image["bytes"], class_names
                index += 1


def faces(folder, labels):
    confirmed = hashes(folder, FACE_FILES)
    mapping = {v: k for k, v in labels.items()}
    if set(mapping) != {"Realism", "Deepfake"}:
        raise ValueError("Realism/Deepfake labels differ")
    target_by_dataset_name = {"real": mapping["Realism"], "fake": mapping["Deepfake"]}
    rows = []
    for sid, _, label, contents, classes in parquet_rows(folder, FACE_FILES):
        if not classes or {name.casefold() for name in classes} != {"real", "fake"}:
            raise ValueError("Invalid 140k Real and Fake Faces label metadata")
        rows.append((sid, target_by_dataset_name[classes[label].casefold()], contents, None))
    if Counter(row[1] for row in rows) != {0: 10000, 1: 10000}:
        raise ValueError("The complete face benchmark must have 10,000 real and 10,000 fake")
    return rows, confirmed


def isic(folder, labels):
    mapping = {v.casefold(): k for k, v in labels.items()}
    if set(mapping) != set(ISIC_LABELS.values()):
        raise ValueError("ISIC category names do not match the model")
    annotations = "ISIC2018_Task3_Test_GroundTruth.zip"
    images = "ISIC2018_Task3_Test_Input.zip"
    confirmed = hashes(folder, {
        annotations: "461561de4d490b9f44bd6f2efd87046cd91ac7ee430ef8e97443c7c33b2912ce",
        images: None,
    })
    with ZipFile(folder / annotations) as source:
        item, = [n for n in source.namelist() if n.endswith("GroundTruth.csv") and not n.startswith("__MACOSX")]
        rows = list(csv.DictReader(io.StringIO(source.read(item).decode("utf-8-sig"))))
    with ZipFile(folder / images) as source:
        index = {Path(n).stem: n for n in source.namelist() if n.lower().endswith(".jpg") and not n.startswith("__MACOSX")}
        if len(index) != 1512 or set(index) != {r["image"] for r in rows}:
            raise ValueError("ISIC image IDs differ from the entire official test split")
        result = []
        for row in rows:
            code, = [k for k in ISIC_LABELS if float(row[k]) == 1]
            sid = row["image"]
            result.append((sid, mapping[ISIC_LABELS[code]], source.read(index[sid]), None))
    return result, confirmed


def rvl(folder, labels, spec):
    confirmed = hashes(folder, spec["data_files"])
    official = [tuple(line.rsplit(maxsplit=1)) for line in (folder / "test.txt").read_text().splitlines()]
    mapping = {v: k for k, v in labels.items()}
    if set(mapping) != set(RVL_LABELS):
        raise ValueError("RVL-CDIP label names differ from the checkpoint")
    with (folder / "test_index.csv").open(newline="", encoding="utf-8") as stream:
        index = list(csv.DictReader(stream))
    if [(row["path"], row["label"]) for row in index] != official:
        raise ValueError("The extracted RVL files differ from the official test manifest")
    rows = [(r["path"], mapping[RVL_LABELS[int(r["label"])]], folder / "test_pages" / r["path"], r["sha256"])
            for r in index]
    return rows, confirmed, True


def fer(folder, labels):
    from PIL import Image

    annotation = "fer2013.csv"
    expected = ("anger", "disgust", "fear", "happy", "sad", "surprise", "neutral")
    mapping = {name: index for index, name in labels.items()}
    if set(mapping) != set(expected):
        raise ValueError("FER label mapping differs")
    confirmed = hashes(folder, {annotation: "3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b"})
    rows, splits = [], Counter()
    with (folder / annotation).open(newline="", encoding="utf-8-sig") as source:
        for index, row in enumerate(csv.DictReader(source)):
            splits[row["Usage"]] += 1
            if row["Usage"] == "PrivateTest":
                pixels = bytes(map(int, row["pixels"].split()))
                if len(pixels) != 48 * 48:
                    raise ValueError(f"Malformed FER row: {index}")
                output = io.BytesIO()
                Image.frombytes("L", (48, 48), pixels).save(output, format="PNG")
                rows.append((f"PrivateTest/row_{index:05d}", mapping[expected[int(row["emotion"])]],
                             output.getvalue(), None))
    if splits != {"Training": 28709, "PublicTest": 3589, "PrivateTest": 3589}:
        raise ValueError(f"FER split counts differ: {splits}")
    return rows, confirmed


def faces_v1(folder, labels):
    if labels != {0: "Fake", 1: "Real"}:
        raise ValueError("Face label mapping differs")
    confirmed = hashes(folder, FACE_FILES)
    mapping = {"fake": 0, "real": 1}
    rows = []
    for sid, _, label, content, classes in parquet_rows(folder, FACE_FILES):
        if not classes or {v.casefold() for v in classes} != set(mapping):
            raise ValueError("Class labels missing in verified face test data")
        rows.append((sid, mapping[classes[label].casefold()], content, None))
    if Counter(row[1] for row in rows) != {0: 10000, 1: 10000}:
        raise ValueError("Face test split must contain 10,000 images per class")
    return rows, confirmed


def read_hotdog(folder, labels, pin):
    import hashlib

    if labels != {0: "hot dog", 1: "not hot dog"}:
        raise ValueError("Hot Dog label indices differ from checkpoint")
    archive = direct(folder / "hotdog.zip")
    check = hashlib.sha1()
    with archive.open("rb") as stream:
        for data in iter(lambda: stream.read(4 << 20), b""):
            check.update(data)
    if check.hexdigest() != pin["sha1"]:
        raise ValueError("Unexpected D2L Hot Dog archive")
    targets = {"hotdog": 0, "not-hotdog": 1}
    rows = []
    with ZipFile(archive) as zipped:
        for member in sorted(zipped.namelist()):
            parts = Path(member).parts
            if len(parts) < 3 or parts[-3] != "test" or Path(member).suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            rows.append((member, targets[parts[-2]], zipped.read(member), None))
    if Counter(row[1] for row in rows) != {0: 400, 1: 400}:
        raise ValueError("D2L published test requires 400 images per class")
    return rows, {"hotdog.zip": file_hash(archive)}, {"publisher_archive_sha1": pin["sha1"]}


def read_kaludi(folder, labels, pin):
    import pyarrow as pa

    files = pin["sha256"]
    confirmed = hashes(folder, files)
    info = json.loads((folder / "processed/valid/dataset_info.json").read_bytes())
    classes = info["features"]["target"]["names"]
    if labels != dict(enumerate(classes)):
        raise ValueError("Kaludi checkpoint labels differ from released dataset")
    with pa.memory_map(str(folder / "processed/valid/dataset.arrow"), "r") as source:
        rows = []
        for batch in pa.ipc.open_stream(source):
            images = batch["image"]
            for index, target in enumerate(batch["target"].to_pylist()):
                row = images[index].as_py()
                if not row["bytes"] or target not in labels:
                    raise ValueError("Missing published Kaludi image bytes or class")
                rows.append((f"valid/{len(rows):04d}", target, row["bytes"], None))
    return rows, confirmed, {"revision": pin["revision"]}


def read_watermark(folder, labels, pin):
    import tarfile

    if labels != {0: "No Watermark", 1: "Watermark"}:
        raise ValueError("Unexpected watermark label indices")
    confirmed = hashes(folder, pin["sha256"])
    prefix = "benchmarks/glm_verified_testset/"
    images = {}
    truth = None
    with tarfile.open(folder / "watermark-benchmark-v18.tar.gz", "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or not name.startswith(prefix):
                continue
            with archive.extractfile(member) as source:
                if name == prefix + "labels.json":
                    truth = json.load(source)
                elif name.startswith(prefix + "images/"):
                    filename = Path(name).name
                    if filename in images:
                        raise ValueError("Duplicate name in the watermark benchmark")
                    images[filename] = source.read()
    if truth is None or {row["filename"] for row in truth} != set(images):
        raise ValueError("The benchmark image list differs from the release labels")
    counts = Counter(row["truth_label"] for row in truth)
    if counts != {"clean": 125, "publisher": 64, "signature": 53, "camera": 9, "stock": 8}:
        raise ValueError(f"Unexpected released watermark classes: {counts}")
    return [(row["filename"], int(row["truth_label"] != "clean"), images[row["filename"]], None)
            for row in truth], confirmed, {"revision": pin["revision"], "source_classes": dict(counts)}


def read_cardd(folder, labels, pin):
    import math
    from collections import defaultdict
    from PIL import Image

    annotation = "annotations/instances_test2017.json"
    confirmed = hashes(folder, {annotation: pin["sha256"][annotation]})
    content = json.loads((folder / annotation).read_bytes())
    names = {name.casefold(): index for index, name in labels.items()}
    if {row["name"] for row in content["categories"]} != set(names):
        raise ValueError("CarDD damage classes do not match checkpoint labels")
    mapping = {row["id"]: names[row["name"]] for row in content["categories"]}
    by_image = defaultdict(list)
    for obj in content["annotations"]:
        by_image[obj["image_id"]].append(obj)
    rows = []
    for image in sorted(content["images"], key=lambda x: x["id"]):
        name = image["file_name"]
        if Path(name).name != name:
            raise ValueError(f"Unexpected CarDD filename: {name}")
        relative = f"images/test/{name}"
        actual = file_hash(direct(folder / relative))
        if actual != pin["sha256"][relative]:
            raise ValueError(f"CarDD image hash differs: {name}")
        confirmed[relative] = actual
        with Image.open(folder / relative) as source:
            dims = (image["width"], image["height"])
            if source.size != dims:
                raise ValueError(f"CarDD annotation dimensions differ: {name}")
            rgb = source.convert("RGB")
            for obj in sorted(by_image[image["id"]], key=lambda x: x["id"]):
                x, y, w, h = obj["bbox"]
                region = (max(0, math.floor(x)), max(0, math.floor(y)),
                          min(dims[0], math.ceil(x + w)), min(dims[1], math.ceil(y + h)))
                if region[2] <= region[0] or region[3] <= region[1] or obj.get("iscrowd", 0):
                    raise ValueError(f"Invalid CarDD crop: {name}/{obj['id']}")
                payload = io.BytesIO()
                rgb.crop(region).save(payload, format="PNG")
                rows.append((f"{name}:{obj['id']}", mapping[obj["category_id"]], payload.getvalue(), None))
    if len(content["images"]) != 374 or len(rows) != len(content["annotations"]):
        raise ValueError("CarDD test image/crop coverage differs")
    return rows, confirmed, {"revision": pin["revision"], "parent_images": 374, "sample_unit": "official bbox crop"}


def specialized(folder, labels, spec):
    loader = {"hotdog": read_hotdog, "kaludi": read_kaludi, "watermark": read_watermark, "cardd": read_cardd}
    return loader[spec["dataset_key"]](folder, labels, spec["data_pin"])


def records(root, labels, spec):
    folder = direct(root / spec["folder"])
    key = spec["dataset_key"]
    if key in ("hotdog", "kaludi", "watermark", "cardd"):
        rows, confirmed, notes = specialized(folder, labels, spec)
    elif key == "rvl":
        rows, confirmed, paths_verified = rvl(folder, labels, spec)
        notes = {"official_image_paths_verified": paths_verified}
    else:
        loader = {"imagenet": imagenet, "fairface": fairface, "faces": faces, "isic": isic, "fer": fer, "faces_v1": faces_v1}[key]
        rows, confirmed = loader(folder, labels)
        notes = {}
    if len(rows) != spec["count"] or len({x[0] for x in rows}) != len(rows):
        raise ValueError("Wrong sample count or duplicate IDs in the official split")
    return rows, confirmed, notes
