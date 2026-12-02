"""Read native predictions and ground-truth records; no scoring."""

from __future__ import annotations

import io
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


def canonical_rle(rle):
    from pycocotools import mask as masks

    if isinstance(rle, str):
        rle = json.loads(rle)
    rle = dict(rle)
    (h, w) = rle["size"]
    if isinstance(rle["counts"], list):
        rle = masks.frPyObjects(rle, h, w)
    elif isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    return rle


def rle_on_image_grid(rle, height, width):
    """Align a mask to the documented image grid using nearest-neighbor only.

    Gold contains 84 released annotations at another proportional resolution.
    Never compare RLEs with unequal grids (COCO otherwise returns negative IoUs).
    """
    import numpy as np
    from PIL import Image
    from pycocotools import mask as masks

    rle = canonical_rle(rle)
    if list(rle["size"]) == [height, width]:
        return rle
    (old_h, old_w) = rle["size"]
    if abs(old_w / old_h - width / height) > 0.02:
        raise ValueError("Annotation aspect ratio does not match the image")
    image = Image.fromarray(masks.decode(rle).astype(np.uint8))
    array = np.asarray(image.resize((width, height), Image.Resampling.NEAREST))
    return masks.encode(np.asfortranarray(array, dtype=np.uint8))


def jsonl_records(path, expected_count=None):
    count = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                count += 1
                yield json.loads(line)
    if expected_count is not None and count != expected_count:
        raise ValueError(f"Incomplete predictions: {count}/{expected_count}")


def point_records(path, dataset_root, dataset_name, expected_count):
    """Match saved predictions against the original annotations, not confidences."""
    dataset_root = Path(dataset_root)
    coco = None
    if dataset_name == "COCO-2017":
        from pycocotools.coco import COCO

        coco = COCO(str(dataset_root / "annotations/lvis_v1_val.json"))
    (last_path, annotation) = (None, None)
    for record in jsonl_records(path, expected_count):
        original = record["original"]
        if coco is not None:
            ann = coco.anns[int(original["annotation_id"])]
            truth = coco.annToRLE(ann)
            image_info = coco.imgs[ann["image_id"]]
            from urllib.parse import urlparse

            image_url = Path(urlparse(image_info["coco_url"]).path)
            source_image = dataset_root / image_url.parent.name / image_url.name
        else:
            filename = dataset_root / original["annotation_file"]
            if filename != last_path:
                annotation = json.loads(filename.read_text())
                last_path = filename
            truth = annotation["annotations"][int(original["annotation_index"])][
                "segmentation"
            ]
            source_image = filename.with_suffix(".jpg")
        yield {
            "sample_id": record["sample_id"],
            "prediction": record["prediction"],
            "truth": truth,
            "image": source_image,
            "metadata": {"dataset": dataset_name, "original": original},
        }


def image_value(value):
    from PIL import Image

    if isinstance(value, dict):
        return (
            Image.open(io.BytesIO(value["bytes"]))
            if value.get("bytes") is not None
            else Image.open(value["path"])
        )
    return Image.open(io.BytesIO(value))


def finegrain_records(predictions, dataset_root, limit=0):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    data = Path(dataset_root) / "data/test-00000-of-00001.parquet"
    index = 0
    for batch in pq.ParquetFile(data).iter_batches(
        batch_size=8, columns=["image", "mask"]
    ):
        for row in batch.to_pylist():
            value = row["mask"]
            if limit and index >= limit:
                return
            with image_value(value) as gt:
                truth = np.asarray(gt.convert("L")) >= 128
            with Image.open(Path(predictions) / f"{index:05d}.png") as pred:
                prediction = np.asarray(pred.convert("L")) >= 128
            yield {
                "sample_id": str(index),
                "prediction": prediction,
                "truth": truth,
                "image": row["image"],
                "metadata": {"dataset": "finegrain-product-masks-lite"},
            }
            index += 1


def medical_records(predictions, dataset_root, case_names):
    import numpy as np
    import SimpleITK as sitk

    root = Path(dataset_root) / "FLARE22Train"
    for case in case_names:
        truth_itk = sitk.ReadImage(str(root / "labels" / case))
        pred_itk = sitk.ReadImage(str(Path(predictions) / case))
        if (
            truth_itk.GetSize() != pred_itk.GetSize()
            or truth_itk.GetSpacing() != pred_itk.GetSpacing()
        ):
            raise ValueError(f"Mismatched medical image geometry: {case}")
        (truth, prediction) = (
            sitk.GetArrayFromImage(truth_itk),
            sitk.GetArrayFromImage(pred_itk),
        )
        for label in sorted(set(np.unique(truth)) | set(np.unique(prediction))):
            if label == 0:
                continue
            yield {
                "sample_id": f"{case}:{label}",
                "prediction": prediction == label,
                "truth": truth == label,
                "volume_source": root
                / "images"
                / case.replace(".nii.gz", "_0000.nii.gz"),
                "metadata": {
                    "case_id": case,
                    "organ_id": int(label),
                    "spacing": list(truth_itk.GetSpacing()),
                    "origin": list(truth_itk.GetOrigin()),
                    "direction": list(truth_itk.GetDirection()),
                    "aggregation": "3D-organ-case-IoU",
                },
            }


def video_records(predictions, gt_root, videos, per_object=False):
    """Full-GT VOS, skip first/last annotated frame; never score only init GT."""
    import numpy as np
    from PIL import Image
    from tqdm.auto import tqdm

    (predictions, gt_root) = (Path(predictions), Path(gt_root))
    for video in tqdm(videos, desc="Video mIoU", unit="video"):
        folder = gt_root / video
        if per_object:
            objects = sorted((p for p in folder.iterdir() if p.is_dir()))
            for obj in objects:
                frames = sorted(obj.glob("*.png"))
                if len(frames) < 3:
                    raise ValueError(
                        f"Full temporal GT is unavailable for {video}/{obj.name}"
                    )
                for frame in frames[1:-1]:
                    with Image.open(frame) as im:
                        truth = np.asarray(im) > 0
                    with Image.open(predictions / video / obj.name / frame.name) as im:
                        prediction = np.asarray(im) > 0
                    yield {
                        "sample_id": f"{video}/{obj.name}/{frame.name}",
                        "group": f"{video}/{obj.name}",
                        "prediction": prediction,
                        "truth": truth,
                        "image": gt_root.parent
                        / "JPEGImages"
                        / video
                        / (frame.stem + ".jpg"),
                        "metadata": {
                            "video_id": video,
                            "object_id": obj.name,
                            "frame": frame.stem,
                            "ignore_first_last": True,
                        },
                    }
        else:
            frames = sorted(folder.glob("*.png"))
            if len(frames) < 3:
                raise ValueError(
                    f"{video}: only initialization GT is public; import an official server J score or use full-GT data"
                )
            object_ids = set()
            for frame in frames:
                with Image.open(frame) as im:
                    object_ids.update(
                        (int(x) for x in np.unique(np.asarray(im)) if x not in (0, 255))
                    )
            for frame in frames[1:-1]:
                with Image.open(frame) as im:
                    truth = np.asarray(im)
                with Image.open(predictions / video / frame.name) as im:
                    prediction = np.asarray(im)
                if prediction.shape != truth.shape:
                    raise ValueError(f"Frame shape mismatch: {video}/{frame.name}")
                valid = truth != 255
                extra = (
                    set((int(x) for x in np.unique(prediction[valid])))
                    - object_ids
                    - {0}
                )
                if extra:
                    raise ValueError(f"Unexpected predicted tracking IDs: {extra}")
                for obj in sorted(object_ids):
                    yield {
                        "sample_id": f"{video}/{obj}/{frame.name}",
                        "group": f"{video}/{obj}",
                        "prediction": (prediction == obj) & valid,
                        "truth": (truth == obj) & valid,
                        "image": gt_root.parent.parent
                        / "JPEGImages"
                        / gt_root.name
                        / video
                        / (frame.stem + ".jpg"),
                        "metadata": {
                            "video_id": video,
                            "object_id": obj,
                            "frame": frame.stem,
                            "ignore_label": 255,
                            "ignore_first_last": True,
                        },
                    }


GOLD_SUBSETS = {
    "metaclip_nps": "metaclip",
    "sa1b_nps": "sa1b",
    "attributes": "attributes",
    "crowded": "crowded",
    "fg_food": "fg_food",
    "fg_sports": "fg_sports_equipment",
    "wiki_common": "wiki_common",
}


def gold_image_path(data, filename):
    return _gold_image_index(str(Path(data).resolve()))[Path(filename).name]


@lru_cache(maxsize=2)
def _gold_image_index(data):
    index = {}
    for file in Path(data).rglob("*"):
        if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            if file.name in index:
                raise ValueError("Ambiguous original Gold image filename")
            index[file.name] = file
    return index


def captured_falcon_records(path, expected):
    for record in jsonl_records(path, expected):
        if "image_size" in record:
            record["image"] = record["image_size"]
        else:
            from PIL import Image

            with Image.open(Path(path).parent / record["source_image"]) as image:
                record["image"] = image.copy()
        yield record


def gold_records(prediction_root, dataset_root, score_threshold=0.3, limit=0):
    """Use all three released annotator sets; macro-average the seven subsets."""
    from tqdm.auto import tqdm

    (predictions, data) = (Path(prediction_root), Path(dataset_root))
    for subset, gt_prefix in GOLD_SUBSETS.items():
        path = (
            predictions
            / f"gold_{subset}"
            / "dumps"
            / f"gold_{subset}"
            / "coco_predictions_segm.json"
        )
        if not path.exists() and subset == "fg_sports":
            path = (
                predictions
                / "gold_fg_sports_equipment/dumps/gold_fg_sports_equipment/coco_predictions_segm.json"
            )
        with path.open() as stream:
            raw = json.load(stream)
        by_image = defaultdict(list)
        for pred in raw:
            if float(pred.get("score", 1)) >= score_threshold:
                by_image[pred["image_id"]].append(pred["segmentation"])
        for annotator in ("a", "b", "c"):
            gt = json.loads(
                (
                    data
                    / "gt-annotations"
                    / f"gold_{gt_prefix}_merged_{annotator}_release_test.json"
                ).read_text()
            )
            unknown = set(by_image) - {image["id"] for image in gt["images"]}
            if unknown:
                raise ValueError(
                    f"Prediction query IDs not in Gold {subset}/{annotator}: {len(unknown)}"
                )
            anns = defaultdict(list)
            for ann in gt["annotations"]:
                if not ann.get("iscrowd", False):
                    anns[ann["image_id"]].append(ann["segmentation"])
            images = gt["images"][: limit or None]
            for image in tqdm(images, desc=f"Gold {subset}/{annotator}", unit="query"):
                image_id = image["id"]
                (h, w) = (image["height"], image["width"])
                yield {
                    "sample_id": f"{subset}/{annotator}/{image_id}",
                    "group": subset,
                    "prediction": [
                        rle_on_image_grid(x, h, w) for x in by_image[image_id]
                    ],
                    "truth": [rle_on_image_grid(x, h, w) for x in anns[image_id]],
                    "image": gold_image_path(data, image["file_name"]),
                    "metadata": {
                        "query": image.get("text_input", ""),
                        "subset": subset,
                        "annotator": annotator,
                        "score_threshold": score_threshold,
                    },
                }
