"""Native classification batches for model-specific dataset and prediction components."""
import json
import sys
from contextlib import contextmanager
from importlib import import_module
from itertools import islice
from random import Random
from pathlib import Path
from types import SimpleNamespace

from src.pipeline import special_classifiers
from src.pipeline.classification import _batches
from src.runtime import create_backend


@contextmanager
def portable_components(model_root, dataset_root, backend, limit, recipe):
    sys.path.insert(0, str(model_root / "inference"))
    api = import_module("classification_runtime.api")
    context = api.ModelContext.from_model_dir(
        model_root, environment={"CLASSIFICATION_DATASET_ROOT": str(dataset_root)}
    )
    samples = import_module("classification_runtime.data").iter_evaluation_samples
    with api.load_predictor(context, device=str(backend.device), require_data=True) as predictor:
        spec = predictor.runtime.spec
        options = spec.get("options", {})
        label_map = options.get("pred_label_map", {})
        ignore_label = options.get("ignore_pred_label")
        categories = {}

        def category(label):
            return categories.setdefault((type(label), label), len(categories))

        def rank(prediction, target, top_k):
            native_ids = prediction.get("topk_ids", [prediction["pred_id"]])
            native_scores = prediction.get("topk_scores")
            if not native_ids or native_ids[0] != prediction["pred_id"]:
                raise ValueError("Native ranking must start with the native prediction")
            if native_scores is None:
                native_scores = [prediction["score"]] + [None] * (len(native_ids) - 1)
            if len(native_ids) != len(native_scores):
                raise ValueError("Native prediction IDs and scores have unequal lengths")
            ranking = []
            used = set()
            excluded = False
            for label, score in zip(native_ids, native_scores, strict=True):
                label = label_map.get(label, label_map.get(str(label), label))
                if ignore_label is not None and type(label) is type(ignore_label) and label == ignore_label:
                    if not ranking:
                        excluded = True
                        break
                    continue
                class_id = category(label)
                if class_id not in used:
                    ranking.append({"class_id": class_id, "score": score})
                    used.add(class_id)
            return (None, None) if excluded else (category(target), ranking[:top_k])

        total = spec["data_spec"]["count"]
        yield (
            samples(predictor.runtime, limit or 0),
            min(total, limit) if limit else total,
            predictor.predict_batch,
            rank,
            lambda: predictor.forward_timing.seconds,
            0,
        )


def classification_components(backend, model, samples, count, prepare, forward, *, gt_only_class=None):
    def predict(images):
        scores = backend.measure(forward, model, prepare(images))
        if scores.ndim != 2 or scores.shape[0] != len(images) or not scores.isfinite().all().item():
            raise ValueError("Expected one finite score vector per image")
        return scores.cpu()

    def rank(scores, target, top_k):
        winner = int(scores.argmax().item())
        values, indices = scores.topk(min(top_k, scores.numel()))
        order = [(winner, float(scores[winner].item()))]
        order.extend((i, v) for i, v in zip(indices.tolist(), values.tolist()) if i != winner)
        target = int(target)
        if not 0 <= target < scores.numel() and target != gt_only_class:
            raise ValueError(f"Label {target} outside the classifier output space")
        return target, [{"class_id": i, "score": v} for i, v in order[:top_k]]

    return samples, count, predict, rank, lambda: backend.forward_seconds, 1


def raw_image_samples(dataset, count):
    for index, row in enumerate(islice(dataset.samples, count)):
        yield row["sample_id"], dataset[index], row["label"]


def native_imagenet_arrow(root):
    from datasets import Dataset, concatenate_datasets

    files = sorted(root.rglob("imagenet-1k-validation-*.arrow"))
    if not files:
        raise FileNotFoundError(f"No ImageNet validation Arrow shards under {root}")
    return concatenate_datasets([Dataset.from_file(str(path)) for path in files])


def load_indexed_images(dataset_root, limit, recipe):
    source = import_module("inference.predict")
    if recipe["dataset_reader"] == "indexed_imagenet":
        images = dataset_root / "val"
        synsets = source.load_synsets(dataset_root / "imagenet1k_synsets.txt")
        rows = source.build_samples(images, synsets, dataset_root / "hf_labels.csv")
    else:
        images, rows, _ = getattr(source, recipe["dataset_function"])(dataset_root)
    selected = source.select_samples(rows, len(rows), limit, recipe["seed"])
    dataset = source.ImageDataset(images, selected)

    def samples():
        for i, (sample_id, target) in enumerate(selected):
            _, image = dataset[i]
            yield sample_id, image, target

    return samples(), len(selected), source


@contextmanager
def transformers_components(model_root, dataset_root, backend, limit, recipe):
    transformers = import_module("transformers")
    weights = model_root / "weights"
    processor_class = getattr(transformers, recipe.get("processor_class", "AutoImageProcessor"))
    opts = recipe.get("processor_options", {})
    processor = processor_class.from_pretrained(weights, local_files_only=True, **opts)
    model_class = getattr(transformers, recipe.get("model_class", "AutoModelForImageClassification"))
    model = backend.prepare_model(model_class.from_pretrained(
        weights, local_files_only=True, **recipe.get("model_options", {})
    ).eval())

    sys.path.insert(0, str(model_root))
    reader = recipe["dataset_reader"]
    if reader == "watermark":
        samples, count = special_classifiers.watermark_samples(model_root, dataset_root, limit)

        def prepare(images):
            return {name: backend.move_batch(value) for name, value in
                    processor(images=images, return_tensors="pt").items()}
    elif reader.startswith("indexed_"):
        samples, count, source = load_indexed_images(dataset_root, limit, recipe)
        collator = source.ImageCollator(processor)

        def prepare(images):
            _, pixels = collator(list(enumerate(images)))
            return {"pixel_values": backend.move_batch(pixels)}
    else:
        load = import_module("inference.data").load
        if reader == "arrow":
            dataset, _, _ = load(dataset_root, model, recipe.get("dataset_kind", "imagenet"), limit)
        else:
            dataset, _, _ = load(dataset_root, model)
        count = min(len(dataset), limit) if limit else len(dataset)
        samples = raw_image_samples(dataset, count)

        def prepare(images):
            return {name: backend.move_batch(value) for name, value in
                    processor(images=images, return_tensors="pt").items()}

    columns = None
    if recipe.get("restrict_to_imagenet1k"):
        mapping = import_module("inference.label_mapping")
        ids, _ = mapping._build_imagenet1k_to_22k_mapping(
            model, str(model_root / "inference/map22kto1k.txt"),
        )
        import torch
        columns = torch.tensor(ids, dtype=torch.long, device=backend.device)

    def forward(network, values):
        return network(**values).logits

    stages = classification_components(backend, model, samples, count, prepare, forward)
    if columns is None:
        yield stages
    else:
        rows, size, predict, rank, timing, warmup = stages
        ids_on_cpu = columns.cpu()

        def restricted(images):
            return predict(images).index_select(1, ids_on_cpu)

        yield rows, size, restricted, rank, timing, warmup


@contextmanager
def timm_components(model_root, dataset_root, backend, limit, recipe):
    import torch
    import timm
    from timm.data import create_transform, resolve_model_data_config

    weights = model_root / "weights"
    files = ("model.safetensors", "pytorch_model.safetensors", "pytorch_model.bin")
    checkpoint = next((weights / name for name in files if (weights / name).is_file()), None)
    if checkpoint is None:
        raise FileNotFoundError(f"No timm checkpoint in {weights}")
    if recipe.get("disable_fused_attention"):
        timm.layers.set_fused_attn(False)
    model = backend.prepare_model(timm.create_model(
        recipe["model_name"], pretrained=True,
        pretrained_cfg_overlay={"source": "", "file": str(checkpoint), "custom_load": False},
    ).eval())
    classes = recipe.get("num_classes", 1000)
    if model.num_classes != classes:
        raise ValueError(f"This recipe requires exactly {classes} output classes")
    transform_options = resolve_model_data_config(model)
    reader = recipe["dataset_reader"]
    if reader == "arrow_21k":
        sys.path.insert(0, str(model_root))
        data = import_module("inference.data")
        data.DATASETS["imagenet-1k"]["root"] = dataset_root
        dataset, _, _ = data._load_arrow_split("imagenet-1k", max_samples=limit)
        count = len(dataset)
        transform_options = {key: transform_options[key]
                             for key in ("input_size", "mean", "std", "crop_pct", "interpolation", "crop_mode")
                             if key in transform_options}

        def rows_21k():
            for i in range(count):
                row = dataset[i]
                yield str(i), row["image"].convert("RGB"), row["label"]

        rows = rows_21k()
    elif reader == "arrow_native":
        if recipe.get("classic_transform"):
            keys = ("input_size", "mean", "std", "crop_pct")
            transform_options = {key: transform_options[key] for key in keys}
            transform_options["crop_mode"] = "center"
        dataset = native_imagenet_arrow(dataset_root)
        count = min(len(dataset), limit) if limit else len(dataset)

        def samples():
            for i in range(count):
                row = dataset[i]
                yield str(i), row["image"].convert("RGB"), row["label"]

        rows = samples()
    else:
        model.config = SimpleNamespace(id2label={i: str(i) for i in range(model.num_classes)})
        sys.path.insert(0, str(model_root))
        load = import_module("inference.data").load
        if reader == "arrow":
            dataset, _, _ = load(dataset_root, model, "timm", limit)
        else:
            dataset, _, _ = load(dataset_root, model)
        count = min(len(dataset), limit) if limit else len(dataset)
        rows = raw_image_samples(dataset, count)

    transform = create_transform(is_training=False, **transform_options)

    def prepare(images):
        return backend.move_batch(torch.stack([transform(image) for image in images]))

    def forward(network, values):
        return network(values)

    yield classification_components(
        backend, model, rows, count, prepare, forward,
        gt_only_class=classes if reader == "arrow_21k" else None,
    )


@contextmanager
def local_components(model_root, dataset_root, backend, limit, recipe):
    import torch

    sys.path.insert(0, str(model_root))
    architecture = recipe["architecture"]
    if architecture == "mobileclip":
        assets = Path(__file__).resolve().parents[2] / "registry" / "classification" / model_root.name
        model, processor, bank = special_classifiers.load_mobileclip(model_root, assets, backend.device)
        samples, count, _ = load_indexed_images(dataset_root, limit, recipe)
    elif architecture == "fastvit":
        model, processor = special_classifiers.load_fastvit(model_root)
        samples, count, _ = load_indexed_images(dataset_root, limit, recipe)
    elif architecture == "cifar100":
        model, processor = special_classifiers.load_cifar100(model_root)
        dataset, _, _ = import_module("inference.data").load(dataset_root, model, "cifar", limit)
        count = min(len(dataset), limit) if limit else len(dataset)
        samples = raw_image_samples(dataset, count)
    else:
        if architecture not in {"mambavision", "mit"}:
            raise ValueError(f"Unknown local architecture: {architecture}")
        model, processor = special_classifiers.load_nvidia(model_root, architecture == "mambavision")
        dataset = native_imagenet_arrow(dataset_root)
        count = min(len(dataset), limit) if limit else len(dataset)

        def rows():
            for i in range(count):
                row = dataset[i]
                yield str(i), row["image"].convert("RGB"), row["label"]

        samples = rows()

    model = backend.prepare_model(model.eval())

    def prepare(images):
        return backend.move_batch(torch.stack([processor(image) for image in images]))

    def forward(network, values):
        result = network(values)
        if architecture == "mobileclip":
            return 100.0 * torch.nn.functional.normalize(result, dim=-1) @ bank
        if isinstance(result, dict):
            return result["logits"]
        return result if isinstance(result, torch.Tensor) else result.logits

    yield classification_components(backend, model, samples, count, prepare, forward)


@contextmanager
def dual_imagenet_components(model_root, dataset_root, backend, limit, recipe):
    import torch
    from timm.data import ImageNetInfo

    sys.path.insert(0, str(model_root / "inference"))
    data = import_module("data_support")
    root = dataset_root / "val"
    synsets = data.load_synsets(dataset_root / "imagenet1k_synsets.txt")
    indexed = data.build_samples(root, synsets, dataset_root / "hf_labels.csv")
    if len(indexed) != 50000 or ImageNetInfo("imagenet-1k").label_names() != synsets:
        raise ValueError("Expected the canonical full ImageNet validation index")
    if limit == 1000:
        first = {}
        for name, label in indexed:
            first.setdefault(label, (name, label))
        selected = [first[i] for i in range(1000)]
    elif limit is not None:
        selected = [indexed[i] for i in sorted(Random(42).sample(range(len(indexed)), limit))]
    else:
        selected = indexed
    lookup = {name: i for i, name in enumerate(ImageNetInfo("imagenet-21k-goog").label_names())}
    mapping = [lookup.get(name) for name in synsets]
    reference = json.loads((model_root / "inference/mlu590_reference.json").read_text(encoding="utf-8"))
    if mapping != reference["class_mapping"]["imagenet1k_id_to_model_id"]:
        raise ValueError("ImageNet-21K mapping differs from the verified reference")
    ids = [i for i, mapped in enumerate(mapping) if mapped is not None]
    columns = torch.tensor([mapping[i] for i in ids], dtype=torch.long)
    dataset = data.ImageDataset(root, selected)
    model, processor = special_classifiers.load_21k_base(model_root)
    model = backend.prepare_model(model.eval())

    def samples():
        for i,(name,label) in enumerate(selected):
            _, image = dataset[i]
            yield name,image,label

    def prepare(images):
        return backend.move_batch(torch.stack([processor(image) for image in images]))

    def forward(network, values):
        return network(values)

    rows, size, predict, _, timing, warmup = classification_components(
        backend, model, samples(), len(selected), prepare, forward,
    )

    def rank(scores, target, top_k):
        if mapping[target] is None:
            return None, None

        def top(values, class_ids=None):
            ranked, positions = values.topk(min(top_k, values.numel()))
            return [{"class_id": i if class_ids is None else class_ids[i], "score": v}
                    for v,i in zip(ranked.tolist(), positions.tolist())]

        return (
            {"global-21843": mapping[target], "restricted-999": target},
            {"global-21843": top(scores), "restricted-999": top(scores.index_select(0, columns), ids)},
        )

    yield rows, size, predict, rank, timing, warmup


COMPONENTS = {
    "portable_classifier": portable_components,
    "transformers_classifier": transformers_components,
    "timm_classifier": timm_components,
    "local_classifier": local_components,
    "dual_imagenet_classifier": dual_imagenet_components,
}


def run(config, recipe, output_path, ground_truth_path, max_images):
    runtime = config["runtime"]
    batch_size, top_k = int(runtime["batch_size"]), int(runtime.get("top_k", 1))
    if min(batch_size, top_k) < 1 or (max_images is not None and max_images < 1):
        raise ValueError("Batch size, top-k and sample limit must be positive")
    if ground_truth_path == output_path:
        raise ValueError("Predictions and ground truth must have distinct output paths")
    backend = create_backend(runtime)
    if backend.device.type == "musa":
        import torch
        torch.musa.set_device(backend.device)
        torch.backends.musa.matmul.allow_tf32 = False
        torch.backends.mudnn.allow_tf32 = False
    dataset_root = Path(config["input"]["image_dir"])
    model_root = Path(config["model_path"])
    components = COMPONENTS[recipe["component"]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    batches = 0
    scored = 0
    with components(model_root, dataset_root, backend, max_images, recipe) as stages:
        samples, expected, predict, rank, forward_seconds, warmup = stages
        print(f"Running {expected} images on {backend.device}", flush=True)
        with (output_path.open("w", encoding="utf-8") as output,
              ground_truth_path.open("w", encoding="utf-8") as truth,
              backend.inference_context()):
            for batch in _batches(samples, batch_size):
                try:
                    predictions = predict([image for _, image, _ in batch])
                    for (sample_id, _, target), prediction in zip(batch, predictions, strict=True):
                        sample_id = str(sample_id)
                        if sample_id in seen:
                            raise ValueError(f"Duplicate sample ID: {sample_id}")
                        seen.add(sample_id)
                        label, ranked = rank(prediction, target, top_k)
                        if ranked is None:
                            continue
                        row = {"sample_id": sample_id, "model_id": config["model_id"], "predictions": ranked}
                        output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        truth.write(json.dumps({"sample_id": sample_id, "target": label}) + "\n")
                        scored += 1
                finally:
                    for _, image, _ in batch:
                        image.close()
                batches += 1
                if batches % 50 == 0:
                    print(f"Inference {len(seen)}/{expected} images", flush=True)
        if len(seen) != expected or scored == 0:
            raise ValueError(f"Incomplete or empty evaluation: {len(seen)}/{expected}, {scored} scored")
        timing = {
            "device": str(backend.device), "samples": len(seen), "scored_samples": scored,
            "batches": batches, "warmup_batches": warmup,
            "mean_forward_ms_per_image": 1000 * forward_seconds() / len(seen),
        }
        output_path.with_suffix(".timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    return scored
