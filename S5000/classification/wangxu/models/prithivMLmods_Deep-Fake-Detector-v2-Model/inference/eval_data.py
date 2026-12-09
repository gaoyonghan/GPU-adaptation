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


def records(root, labels, spec):
    folder = direct(root / spec["folder"])
    key = spec["dataset_key"]
    if key == "rvl":
        rows, confirmed, paths_verified = rvl(folder, labels, spec)
        notes = {"official_image_paths_verified": paths_verified}
    else:
        loader = {"imagenet": imagenet, "fairface": fairface, "faces": faces, "isic": isic}[key]
        rows, confirmed = loader(folder, labels)
        notes = {}
    if len(rows) != spec["count"] or len({x[0] for x in rows}) != len(rows):
        raise ValueError("Wrong sample count or duplicate IDs in the official split")
    return rows, confirmed, notes
