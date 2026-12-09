from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import tempfile
import uuid
from pathlib import Path

SCHEMA = "model-eval/score-classification/v1"
POLICY = {
    "task": "single_label_classification",
    "top_k": [1, 5],
    "top5_when_classes_below_five": "not_applicable",
    "top5_when_ranking_missing": "unavailable",
    "ranking": "preserve_native_order_no_new_tie_break",
    "macro_labels": "observed_ground_truth_classes",
    "zero_division": 0,
    "unit": "fraction",
    "sample_weight": "uniform",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_predictions(rows, categories):
    require(isinstance(rows, list) and rows, "empty or invalid prediction list")
    ids = set()
    for row in rows:
        sid = row.get("sample_id")
        require(isinstance(sid, str) and sid and sid not in ids,
                "invalid/duplicate prediction sample_id")
        ids.add(sid)
        pred = row.get("prediction")
        require(integer(pred) and pred in categories,
                "prediction outside declared class space")
        ranked = row.get("topk")
        require(isinstance(ranked, list) and ranked and ranked[0] == pred,
                "topk must start with native prediction")
        require(all(integer(v) and v in categories for v in ranked)
                and len(set(ranked)) == len(ranked),
                "invalid/repeated topk classes")
        scores = row.get("scores")
        if scores is not None:
            require(isinstance(scores, list) and len(scores) == len(ranked),
                    "scores must align with topk")
            require(all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) for v in scores), "nonfinite scores")
            require(all(a >= b for a, b in zip(scores, scores[1:])),
                    "scores disagree with native ranking")
    return ids


def validate_annotation(annotation):
    require(isinstance(annotation, dict), "annotation must be an object")
    cats = annotation.get("categories")
    require(isinstance(cats, list) and cats, "full declared category space required")
    cat_ids = [r.get("id") for r in cats]
    require(all(integer(v) and v >= 0 for v in cat_ids)
            and len(set(cat_ids)) == len(cat_ids), "invalid/duplicate categories")
    require(all(isinstance(c.get("name"), str) and c["name"] for c in cats),
            "category names required")
    category_ids = set(cat_ids)
    samples = annotation.get("samples")
    require(isinstance(samples, list) and samples, "empty selected GT scope")
    ids = set()
    for row in samples:
        sid = row.get("sample_id")
        require(isinstance(sid, str) and sid and sid not in ids,
                "invalid/duplicate GT sample_id")
        ids.add(sid)
        require(integer(row.get("label")) and row["label"] in category_ids,
                "GT label outside declared classes")
    return ids, category_ids


def load_evaluator(project):
    path = Path(project) / "classification" / "evaluate.py"
    spec = importlib.util.spec_from_file_location(
        "_shared_classification_evaluator", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    (fd, tmp) = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(
                value,
                stream,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def name(value):
    if (
        not isinstance(value, str)
        or not value
        or Path(value).name != value
        or (value in (".", ".."))
    ):
        raise ValueError("Invalid model name")
    return value


def typed_label(value):
    if type(value) not in (int, str):
        raise ValueError("Class labels must be integers or strings")
    return (type(value).__name__, value)


def relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def dataset_name(specification):
    names = set()
    for value in specification.get("dataset_links", {}).values():
        if not isinstance(value, str) or not value.startswith("../../Dataset/"):
            raise ValueError("Unexpected original dataset reference")
        names.add(name(value[len("../../Dataset/") :].split("/")[0]))
    if len(names) != 1:
        raise ValueError("Exactly one original dataset directory is required per model")
    return next(iter(names))


def package_root(model, dataset, *, paths):
    return paths.RESULT_DIR / (name(dataset) + "_" + name(model) + "_imagenet")


def validate_bundle_location(bundle, model, dataset, *, paths):
    expected = package_root(model, dataset, paths=paths).resolve()
    if bundle.parent.name != "runs" or bundle.parent.parent != expected:
        raise ValueError(
            "Bundle is outside the dataset/model-specific evaluation directory"
        )


class BundleWriter:
    def __init__(
        self, model_dir, specification, labels, *, sample_limit=0, run_id=None, paths
    ):
        self.paths = paths
        self.model_dir = Path(model_dir).resolve()
        self.project = self.model_dir.parents[3]
        self.root = self.paths.DATASET_ROOT
        self.model = name(self.model_dir.name)
        run_id = name(run_id or uuid.uuid4().hex)
        self.dataset = dataset_name(specification)
        self.package_root = package_root(self.model, self.dataset, paths=self.paths)
        self.result_run = self.paths.RESULT_DIR / "runs" / run_id
        self.directory = self.package_root / "runs" / run_id
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(
            (
                (self.directory / p).exists()
                for p in ("protocol.json", "annotations.json", "predictions.json")
            )
        ):
            raise FileExistsError(
                "This run already contains predictions; refusing to reuse it"
            )
        self.spec = specification
        self.limit = sample_limit
        self.options = specification.get("options", {})
        self.mapping = self.options.get("pred_label_map") or {}
        self.ignored = self.options.get("ignore_pred_label")
        (self.categories, self.category_ids) = ([], {})
        (self.samples, self.predictions, self.excluded) = ([], [], [])
        self.seen = set()
        self.input_count = 0
        self.labels = labels
        for label, title in labels.items():
            mapped = self.map_label(label)
            if not self.is_ignored(mapped):
                self.category(mapped, str(title))
        self.declared_label_count = len(labels)
        for row in specification.get("data_spec", {}).get("rows", []):
            if "true_id" in row:
                self.category(row["true_id"])

    def map_label(self, value):
        typed_label(value)
        return self.mapping.get(value, self.mapping.get(str(value), value))

    def is_ignored(self, value):
        return self.ignored is not None and typed_label(value) == typed_label(
            self.ignored
        )

    def category(self, value, title=None):
        key = typed_label(value)
        if key not in self.category_ids:
            cid = len(self.categories)
            self.category_ids[key] = cid
            self.categories.append(
                {"id": cid, "name": title or str(value), "original_label": value}
            )
        return self.category_ids[key]

    def add(self, sample_id, prediction, truth, image):
        key = typed_label(sample_id)
        sid = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
        if sid in self.seen:
            raise ValueError("Duplicate sample ID")
        self.seen.add(sid)
        self.input_count += 1
        if len(self.labels) != self.declared_label_count:
            for label, title in self.labels.items():
                mapped = self.map_label(label)
                if not self.is_ignored(mapped):
                    self.category(mapped, str(title))
            self.declared_label_count = len(self.labels)
        mapped = self.map_label(prediction["pred_id"])
        if self.is_ignored(mapped):
            self.excluded.append(
                {
                    "sample_id": sid,
                    "prediction": mapped,
                    "reason": "original_ignore_pred_label",
                }
            )
            return
        gt = self.category(truth)
        predicted = self.category(mapped)
        ranking = prediction.get("topk_ids", [prediction["pred_id"]])
        if not ranking or ranking[0] != prediction["pred_id"]:
            raise ValueError("Native ranking must start with the existing prediction")
        (ranked, used) = ([], set())
        for label in ranking:
            mapped_label = self.map_label(label)
            if self.is_ignored(mapped_label):
                continue
            cid = self.category(mapped_label)
            if cid not in used:
                ranked.append(cid)
                used.add(cid)
        if not ranked or ranked[0] != predicted:
            raise ValueError("Label mapping changed the top-1 decision")
        self.samples.append({"sample_id": sid, "label": gt})
        row = {"sample_id": sid, "prediction": predicted, "topk": ranked}
        scores = prediction.get("topk_scores")
        if scores is not None and len(scores) == len(ranked):
            row["scores"] = [float(v) for v in scores]
        self.predictions.append(row)

    def finish(self, expected):
        if self.input_count != expected or not self.samples:
            raise ValueError(
                f"Incomplete or empty evaluation scope: {self.input_count}/{expected}"
            )
        annotation = {"categories": self.categories, "samples": self.samples}
        validate_annotation(annotation)
        validate_predictions(self.predictions, {c["id"] for c in self.categories})
        write_json(self.directory / "annotations.json", annotation)
        write_json(self.directory / "predictions.json", self.predictions)
        if self.excluded:
            write_json(self.directory / "excluded.json", self.excluded)
        datasets = [self.dataset]
        protocol = {
            "schema": SCHEMA,
            "evaluation": POLICY,
            "scoring_ready": True,
            "model": self.model,
            "dataset": datasets,
            "completed_sample_ids": [r["sample_id"] for r in self.samples],
            "prediction_count": len(self.predictions),
            "inference_sample_count": self.input_count,
            "sample_limit": self.limit,
            "artifact_sha256": {
                p: file_hash(self.directory / p)
                for p in ["annotations.json", "predictions.json"]
            },
            "qualification": {
                "kind": "original_configured_dataset",
                "data_kind": self.spec.get("data_spec", {}).get("kind"),
                "pred_label_map": self.mapping,
                "ignore_pred_label": self.ignored,
                "excluded_samples": len(self.excluded),
                "image_layout": "sample-identifiers-only; no exported image files",
            },
            "native_execution": [
                "existing native top1 retained; available native class rankings exported"
            ],
            "limitations": [
                "Top-5 is unavailable when native output provides only a final label."
            ],
        }
        write_json(self.directory / "protocol.json", protocol)
        write_json(
            self.directory / "inference_output.json",
            {
                "state": "completed",
                "task": "classification",
                "model": self.model,
                "bundles": ["."],
                "input_scope": {
                    "inference_images": self.input_count,
                    "evaluated_images": len(self.predictions),
                    "max_images": self.limit,
                },
            },
        )
        write_json(
            self.result_run / "evaluation_bundle.json",
            {
                "model": self.model,
                "dataset": self.dataset,
                "complete": True,
                "bundle": relative(self.directory, self.result_run),
                "schema": SCHEMA,
            },
        )
        if not self.limit:
            write_json(
                self.package_root / "inference_output.json",
                {
                    "state": "completed",
                    "task": "classification",
                    "model": self.model,
                    "bundles": [relative(self.directory, self.package_root)],
                    "input_scope": {
                        "inference_images": self.input_count,
                        "evaluated_images": len(self.predictions),
                        "max_images": 0,
                    },
                },
            )
            write_json(
                self.paths.RESULT_DIR / "latest_inference.json",
                {
                    "model": self.model,
                    "dataset": self.dataset,
                    "bundle": relative(self.directory, self.paths.RESULT_DIR),
                    "complete": True,
                },
            )
        return self.directory


def latest_bundle(model_dir, *, paths):
    model_dir = Path(model_dir).resolve()
    parent = paths.RESULT_DIR
    marker = json.loads((parent / "latest.json").read_text())
    value = marker["bundle"]
    if not isinstance(value, str) or Path(value).is_absolute():
        raise ValueError("Bundle must be relative")
    bundle = (parent / value).resolve(strict=True)
    validate_bundle_location(bundle, model_dir.name, marker["dataset"], paths=paths)
    return bundle


def validate_media(bundle, annotation):
    """Compatibility hook: scoring needs labels/predictions, never image files."""
    for row in annotation["samples"]:
        for key in ("image", "source"):
            value = row.get(key)
            if value is not None and (
                not isinstance(value, str) or Path(value).is_absolute()
            ):
                raise ValueError("Legacy image references must remain relative")


def score_bundle(model_dir, bundle=None, output=None, *, publish=False, paths):
    model_dir = Path(model_dir).resolve()
    bundle = (
        latest_bundle(model_dir, paths=paths)
        if bundle is None
        else Path(bundle).resolve(strict=True)
    )
    root = paths.RESULT_DIR
    if not bundle.is_relative_to(paths.RESULT_DIR):
        raise ValueError("Bundle must be in this model result directory")
    evaluator = load_evaluator(model_dir.parents[3])
    protocol = json.loads((bundle / "protocol.json").read_text())
    if protocol.get("model") != model_dir.name:
        raise ValueError("Wrong model in protocol")
    datasets = protocol.get("dataset")
    if not isinstance(datasets, list) or len(datasets) != 1:
        raise ValueError("Invalid dataset identity")
    validate_bundle_location(bundle, model_dir.name, datasets[0], paths=paths)
    target = (
        Path(output) if output is not None else paths.RESULT_DIR / "results.json"
    ).resolve()
    if protocol.get("sample_limit") and target == paths.RESULT_DIR / "results.json":
        raise ValueError("Limited-sample evaluation requires a separate result file")
    if (
        not target.is_relative_to(paths.RESULT_DIR)
        or target.is_relative_to(paths.RESULT_DIR / "runs")
        or target.is_relative_to(package_root(model_dir.name, datasets[0], paths=paths))
    ):
        raise ValueError(
            "Results must remain in this model result directory, outside input bundles"
        )
    result = evaluator.evaluate(bundle)
    write_json(target, result)
    if (
        publish
        and (not protocol.get("sample_limit"))
        and (target == paths.RESULT_DIR / "results.json")
    ):
        parent = root
        base = package_root(model_dir.name, datasets[0], paths=paths)
        write_json(
            base / "inference_output.json",
            {
                "state": "completed",
                "task": "classification",
                "model": model_dir.name,
                "bundles": [relative(bundle, base)],
                "input_scope": {
                    "inference_images": protocol["inference_sample_count"],
                    "evaluated_images": protocol["prediction_count"],
                    "max_images": 0,
                },
            },
        )
        write_json(
            parent / "latest.json",
            {
                "model": model_dir.name,
                "dataset": datasets[0],
                "bundle": relative(bundle, parent),
                "schema": evaluator.SCHEMA,
                "complete": True,
            },
        )
    return result
