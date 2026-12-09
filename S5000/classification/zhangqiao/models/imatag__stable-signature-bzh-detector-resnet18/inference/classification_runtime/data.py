def read_hf_image_column(root, split, column):
    """Read the original Arrow image column if feature metadata is too new."""
    import json
    import pyarrow as pa

    if (root / "dataset_dict.json").is_file():
        bundle = json.loads((root / "dataset_dict.json").read_text())
        if split not in bundle["splits"]:
            raise ValueError(f"Missing original dataset split: {split}")
        root = root / split
    state = json.loads((root / "state.json").read_text())
    tables = []
    for descriptor in state["_data_files"]:
        shard = (root / descriptor["filename"]).resolve(strict=True)
        if not shard.is_relative_to(root.resolve()):
            raise ValueError(f"Arrow shard escapes the dataset: {shard}")
        with pa.memory_map(str(shard), "r") as source:
            tables.append(pa.ipc.open_stream(source).read_all().select([column]))
    return pa.concat_tables(tables).column(column)


def iter_evaluation_samples(bundle, maximum=0):
    import io
    from pathlib import Path
    from zipfile import ZipFile

    from PIL import Image

    spec = bundle.spec["data_spec"]
    kind = spec["kind"]
    rows = spec.get("rows", [])
    if maximum:
        rows = rows[:maximum]

    path = bundle.resolve_data

    if kind == "hf_disk":
        from datasets import DatasetDict, load_from_disk

        root = path(spec["root"])
        split = spec.get("split", "train")
        column = spec.get("image_column", "image")
        raw_images = None
        try:
            dataset = load_from_disk(str(root))
            if isinstance(dataset, DatasetDict):
                dataset = dataset[split]
        except TypeError as error:
            if "must be called with a dataclass type or instance" not in str(error):
                raise
            raw_images = read_hf_image_column(root, split, column)
        for i, record in enumerate(rows):
            index = record["index"]
            value = raw_images[index].as_py() if raw_images is not None else dataset[index][column]
            if isinstance(value, Image.Image):
                image = value.convert("RGB")
            elif isinstance(value, (bytes, bytearray)):
                with Image.open(io.BytesIO(value)) as opened:
                    image = opened.convert("RGB")
            elif isinstance(value, dict) and value.get("bytes") is not None:
                with Image.open(io.BytesIO(value["bytes"])) as opened:
                    image = opened.convert("RGB")
            elif isinstance(value, dict) and value.get("path"):
                with Image.open(path(spec["root"]) / value["path"]) as opened:
                    image = opened.convert("RGB")
            else:
                raise ValueError(
                    f"No offline image for dataset index {record['index']}"
                )
            yield i, image, record["true_id"]
    elif kind == "image_paths":
        for i, record in enumerate(rows):
            filename = path(record["path"])
            with Image.open(filename) as opened:
                # Preserve grayscale mammograms before official preprocessing.
                image = opened.convert("L" if spec.get("grayscale") else "RGB")
            image.info["_coco_source_path"] = str(filename)
            yield i, image, record["true_id"]
    elif kind == "imagefolder":
        # Mirror torchvision's alphabetically sorted folder/file enumeration.
        import os

        extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".ppm",
            ".bmp",
            ".pgm",
            ".tif",
            ".tiff",
            ".webp",
        )
        dataset_root = path(spec["root"])
        classes = sorted(p.name for p in dataset_root.iterdir() if p.is_dir())
        index = 0
        for class_id, class_name in enumerate(classes):
            for current, _, files in sorted(
                os.walk(dataset_root / class_name, followlinks=True)
            ):
                for name in sorted(files):
                    if not name.lower().endswith(extensions):
                        continue
                    with Image.open(Path(current) / name) as opened:
                        image = opened.convert("RGB")
                    image.info["_coco_source_path"] = str(
                        (Path(current) / name).resolve()
                    )
                    yield index, image, class_id
                    index += 1
                    if maximum and index >= maximum:
                        return
        if index != spec["count"]:
            raise RuntimeError(
                f"ImageFolder sample count changed: {index} != {spec['count']}"
            )
    elif kind == "parquet":
        import pyarrow.parquet as pq

        index = 0
        for filename in spec["files"]:
            reader = pq.ParquetFile(path(filename))
            for batch in reader.iter_batches(
                batch_size=128, columns=["image", "label"]
            ):
                data = batch.to_pydict()
                for value, label in zip(data["image"], data["label"]):
                    if isinstance(value, dict) and value.get("bytes") is not None:
                        with Image.open(io.BytesIO(value["bytes"])) as opened:
                            image = opened.convert("RGB")
                    else:
                        raise ValueError(
                            f"Parquet record {index} is not self-contained"
                        )
                    yield index, image, int(label)
                    index += 1
                    if maximum and index >= maximum:
                        return
        if index != spec["count"]:
            raise RuntimeError(
                f"Parquet sample count changed: {index} != {spec['count']}"
            )
    elif kind == "ahcd":
        import numpy as np
        import pandas as pd

        images = pd.read_csv(path(spec["images_csv"]), header=None).to_numpy(
            dtype=np.uint8
        )
        labels = (
            pd.read_csv(path(spec["labels_csv"]), header=None)
            .to_numpy(dtype=np.int64)
            .reshape(-1)
        )
        if (int(labels.min()), int(labels.max())) == (1, 28):
            labels = labels - 1
        elif (int(labels.min()), int(labels.max())) != (0, 27):
            raise ValueError("AHCD labels must be 0..27 or 1..28")
        if len(images) != spec["count"] or len(labels) != spec["count"]:
            raise ValueError("AHCD test sample count changed")
        count = min(maximum, len(labels)) if maximum else len(labels)
        for i in range(count):
            # The model preprocessing applies [-1,1] normalization later.
            image = Image.fromarray(images[i].reshape(32, 32).T)
            yield i, image, int(labels[i])
    elif kind == "trashnet":
        from contextlib import ExitStack

        with ExitStack() as stack:
            archives = {
                name: stack.enter_context(ZipFile(path(virtual)))
                for name, virtual in spec["archives"].items()
            }
            for i, record in enumerate(rows):
                with Image.open(
                    io.BytesIO(archives[record["archive"]].read(record["member"]))
                ) as opened:
                    image = opened.convert("RGB")
                yield i, image, record["true_id"]
    else:
        raise ValueError(f"Unsupported evaluation data kind: {kind}")
