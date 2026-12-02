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

        dataset = load_from_disk(str(path(spec["root"])))
        if isinstance(dataset, DatasetDict):
            dataset = dataset[spec.get("split", "train")]
        for i, record in enumerate(rows):
            raw = dataset[record["index"]]
            column = spec.get("image_column", "image")
            value = raw[column]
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
