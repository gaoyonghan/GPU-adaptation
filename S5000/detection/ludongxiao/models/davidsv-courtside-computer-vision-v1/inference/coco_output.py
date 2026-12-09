"""Publish the unified detector bundle without running the evaluator."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

BUNDLE = "standardized_detection"
COCO_SCHEMA = "model-eval/score-coco-bbox/v1"
POLICY = dict(
    iou_type="bbox",
    iou_thresholds=[(50 + 5 * i) / 100 for i in range(10)],
    recall_thresholds=[i / 100 for i in range(101)],
    max_detections=[1, 10, 100],
    area_ranges=[[0, 1e10], [0, 1024], [1024, 9216], [9216, 1e10]],
    area_labels=["all", "small", "medium", "large"],
    use_categories=True,
    score_unit="fraction",
    undefined_metric=None,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def category_map(data):
    rows = data["categories"]
    classes = {row["id"]: row["name"] for row in rows}
    if len(classes) != len(rows) or not all(
        type(key) is int and isinstance(name, str) for key, name in classes.items()
    ):
        raise ValueError("Ground-truth category IDs and names must be unique by ID.")
    return classes


def prepare_ground_truth(classes, official, selected, custom=None):
    if custom is None:
        official_classes = category_map(official)
        if any(official_classes.get(key) != name for key, name in classes.items()):
            return None
        # Keep every selected image, including negatives. Only the evaluated
        # category scope changes; official annotation records stay verbatim.
        source = dict(
            official,
            categories=[row for row in official["categories"] if row["id"] in classes],
            annotations=[row for row in official["annotations"] if row["category_id"] in classes],
        )
    else:
        source = read_json(custom)
    if classes != category_map(source):
        raise ValueError("Ground-truth category IDs and names must match the model output.")
    selected_ids = {row["id"] for row in selected}
    source_images = {row["id"]: row for row in source["images"]}
    if len(source_images) != len(source["images"]) or not selected_ids <= source_images.keys():
        raise ValueError("Ground truth must cover all processed COCO image IDs without duplicates.")
    for row in selected:
        other = source_images[row["id"]]
        for key in ("id", "file_name", "width", "height"):
            if type(other[key]) is not type(row[key]) or other[key] != row[key]:
                raise ValueError(f"Ground-truth image {row['id']} has a different {key}.")
    images = [row for row in source["images"] if row["id"] in selected_ids]
    annotations = [row for row in source["annotations"] if row["image_id"] in selected_ids]
    ids = set()
    for row in annotations:
        if (
            type(row["id"]) is not int or row["id"] in ids
            or type(row["image_id"]) is not int or type(row["category_id"]) is not int
            or row["category_id"] not in classes
            or type(row["iscrowd"]) is not int or row["iscrowd"] not in (0, 1)
        ):
            raise ValueError("Ground-truth annotation has invalid IDs, category or iscrowd.")
        ids.add(row["id"])
        box, area = row["bbox"], row["area"]
        if (
            not isinstance(box, list) or len(box) != 4
            or any(type(value) not in (int, float) for value in (*box, area))
            or min(box[2], box[3], area) < 0
        ):
            raise ValueError("Ground-truth bbox and area must use COCO xywh.")
    return dict(source, images=images, annotations=annotations)


def publish(run_dir, run, ground_truth, custom=None):
    """Add a completed run manifest; existing predictions and timing stay intact."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "inference_output.json"
    bundle_path = run_dir / BUNDLE
    if manifest_path.exists() or bundle_path.exists():
        raise FileExistsError(f"Standardized detection output already exists: {run_dir}")
    predictions = run_dir / "predictions.json"
    if sha256(predictions) != run["predictions_sha256"]:
        raise ValueError(f"Predictions differ from the completed run: {predictions}")

    manifest = dict(state="completed", task="detection", scoring_ready=ground_truth is not None,
                    bundles=[])
    if ground_truth is None:
        manifest["reason"] = (
            "No matching ground truth for this model on the selected COCO 2017 images. "
            "Supply matching COCO-format annotations with inference.py --annotations."
        )
    with tempfile.TemporaryDirectory(prefix=".bundle-", dir=run_dir) as tmp:
        stage = Path(tmp)
        if ground_truth is not None:
            bundle = stage / BUNDLE
            bundle.mkdir()
            write_json(bundle / "annotations.json", ground_truth)
            shutil.copyfile(predictions, bundle / "predictions.json")
            protocol = dict(
                schema=COCO_SCHEMA,
                scoring_ready=True,
                evaluation=POLICY,
                completed_image_ids=run["completed_image_ids"],
                prediction_count=run["prediction_count"],
                model=run["model"],
                dataset=dict(id=run["dataset"], scope=run["scope"],
                             category_ids=[row["id"] for row in ground_truth["categories"]],
                             category_scope="sports ball and tennis racket; only model tennis_ball/racket projected; all selected images including negatives",
                             ground_truth="official" if custom is None else "custom",
                             ground_truth_source_sha256=run["annotations_sha256"]
                             if custom is None else sha256(custom)),
                artifact_sha256={
                    "annotations.json": sha256(bundle / "annotations.json"),
                    "predictions.json": run["predictions_sha256"],
                },
            )
            write_json(bundle / "protocol.json", protocol)
            manifest["bundles"].append(BUNDLE)
        write_json(stage / manifest_path.name, manifest)
        if ground_truth is not None:
            bundle.rename(bundle_path)
        (stage / manifest_path.name).rename(manifest_path)
