import json
from itertools import islice
from pathlib import Path

from src.data.image_folder import list_images, load_rgb_images, sample_id
from src.registry import build_lineage
from src.runtime import create_backend


def _batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def run(config, model_record, output_path, max_images=None):
    runtime_config = config["runtime"]
    batch_size = int(runtime_config["batch_size"])
    top_k = int(runtime_config.get("top_k", 5))
    if batch_size < 1 or top_k < 1:
        raise ValueError("runtime.batch_size and runtime.top_k must be positive")
    if max_images is not None and max_images < 1:
        raise ValueError("max_images must be positive")

    backend = create_backend(runtime_config)
    if backend.measure_forward and model_record["lineage"] != "direct_score_classification":
        raise ValueError("Forward timing is supported for direct-score classification")
    lineage = build_lineage(model_record, config["model_path"], backend)

    image_root = Path(config["input"]["image_dir"])
    paths = list_images(image_root, config["input"].get("recursive", False))
    if max_images is not None:
        paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No supported images found in {image_root}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if backend.measure_forward:
        print(f"Running {len(paths)} images on {backend.device}", flush=True)
    completed = 0
    with output_path.open("w", encoding="utf-8") as output, backend.inference_context():
        for batch_index, path_batch in enumerate(_batches(paths, batch_size), start=1):
            images = load_rgb_images(path_batch)
            try:
                predictions = lineage.predict_batch(images, top_k)
                for path, ranked in zip(path_batch, predictions, strict=True):
                    record = {
                        "sample_id": sample_id(path, image_root),
                        "model_id": config["model_id"],
                        "predictions": ranked,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
            finally:
                for image in images:
                    image.close()
            completed += len(path_batch)
            if backend.measure_forward and batch_index % 50 == 0:
                print(f"Inference {completed}/{len(paths)} images", flush=True)
    if backend.measure_forward:
        timing = {
            "device": str(backend.device),
            "samples": len(paths),
            "scored_samples": len(paths),
            "batches": backend.forward_batches,
            "warmup_batches": 1,
            "mean_forward_ms_per_image": 1000 * backend.forward_seconds / len(paths),
        }
        output_path.with_suffix(".timing.json").write_text(
            json.dumps(timing, indent=2) + "\n", encoding="utf-8"
        )
    return len(paths)
