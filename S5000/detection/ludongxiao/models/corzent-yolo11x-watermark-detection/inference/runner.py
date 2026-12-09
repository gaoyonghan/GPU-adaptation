"""Dataset input, synchronized FP32 forward timing and standard detection output."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from datetime import datetime, timezone


from coco_output import prepare_ground_truth, publish, read_json, sha256, write_json


def coco_root(project_root, override=None):
    candidate = Path(override or os.environ.get("DETECTION_DATASET_ROOT") or
                     project_root / "dataset/sora-watermark-dataset").resolve(strict=True)
    if not ((candidate / "dataset_manifest.json").is_file() or
            (candidate / "annotations/instances_val2017.json").is_file()):
        raise FileNotFoundError("Expected dataset_manifest.json or standard COCO2017 annotations")
    return candidate


def python_environment(model_dir, project_root):
    custom_interpreter = os.environ.get("DETECTION_PYTHON")
    environment = model_dir.parents[1] / "environment"
    conda = project_root.parent / "workspace/shared/miniconda3"
    base = conda / "envs/ludongxiao_musa"
    shared_python = base / "bin/python3.10"
    if not custom_interpreter and not (shared_python.is_file() and os.access(shared_python, os.X_OK)):
        return
    env = os.environ.copy()
    python = Path(custom_interpreter).resolve(strict=True) if custom_interpreter else shared_python
    if not custom_interpreter:
        with (environment / "model_environment.csv").open(newline="", encoding="utf-8") as stream:
            mapping = {row["model_dir"]: row["environment"] for row in csv.DictReader(stream)}
        overlay = environment / ".runtime" / mapping[model_dir.name]
        if overlay.is_dir():
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(overlay), env.get("PYTHONPATH"))))
    libraries = [str(folder) for folder in (python.parent.parent / "lib", conda / "lib", Path("/usr/local/musa/lib")) if folder.is_dir()]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (*libraries, env.get("LD_LIBRARY_PATH"))))
    env["DETECTION_ENV_READY"] = str(model_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.execve(python, [str(python), "-u", *sys.argv], env)


def run(model_dir, model_name, load_adapter, default_annotations=None):
    parser = argparse.ArgumentParser(description=f"Run {model_name} on the selected detection dataset.")
    parser.add_argument("--dataset", type=Path, help="Dataset root containing dataset_manifest.json; defaults to sora-watermark-dataset validation.")
    parser.add_argument("--annotations", type=Path, help="Matching COCO-format ground truth for this model.")
    parser.add_argument("--output-dir", type=Path, help="New run directory inside this model's result/ directory.")
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--limit", type=int, help="Process the first N image IDs for a smoke run.")
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 0 or args.limit is not None and args.limit < 1:
        parser.error("--warmup must be non-negative and --limit must be positive")
    project_root = model_dir.parents[3]
    if os.environ.get("DETECTION_ENV_READY") != str(model_dir):
        python_environment(model_dir, project_root)

    dataset = coco_root(project_root, args.dataset)
    config_path = dataset / "dataset_manifest.json"
    config = read_json(config_path) if config_path.is_file() else dict(
        id="coco2017_val", name="COCO2017", split="val2017",
        annotations="annotations/instances_val2017.json", images_dir="val2017")
    annotation_path = (dataset / config["annotations"]).resolve(strict=True)
    if not annotation_path.is_relative_to(dataset):
        raise ValueError("Dataset annotations escape the dataset root")
    annotations = read_json(annotation_path)
    images = sorted(annotations["images"], key=lambda image: image["id"])
    selected = images[:args.limit]
    if not selected or len({image["id"] for image in images}) != len(images):
        raise ValueError("The selected COCO image IDs must be unique and nonempty.")
    if args.limit and args.limit > len(images):
        raise ValueError("--limit exceeds the image count.")
    image_root = (dataset / config["images_dir"]).resolve(strict=True)
    if not image_root.is_relative_to(dataset):
        raise ValueError("Dataset image root escapes the dataset root")
    for image in selected:
        path = (image_root / image["file_name"]).resolve(strict=True)
        if not path.is_relative_to(image_root) or not path.is_file():
            raise FileNotFoundError(path)

    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import torch
    if args.device.startswith("musa"):
        import torch_musa
    device = torch.device(args.device)
    accelerator = None if device.type == "cpu" else getattr(torch, device.type)
    if accelerator is not None and not accelerator.is_available():
        raise RuntimeError(f"Requested accelerator unavailable: {device}")
    if device.type == "musa":
        torch.backends.mudnn.allow_tf32 = False
        torch.backends.musa.matmul.allow_tf32 = False
    elif device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")

    def sync():
        if accelerator is not None:
            accelerator.synchronize(device)

    result = (model_dir / "result").resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or (result / f"{config['id']}_{stamp}")).resolve()
    if output == result or not output.is_relative_to(result):
        parser.error("--output-dir must be inside this model's result/ directory")
    if output.exists():
        raise FileExistsError(output)
    custom_annotations = args.annotations or default_annotations
    if custom_annotations is not None:
        custom_annotations = custom_annotations.resolve(strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inference-", dir=output.parent) as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        model, classes, preprocess, decode = load_adapter(model_dir, device, annotations["categories"], stage)
        ground_truth = prepare_ground_truth(classes, annotations, selected, custom_annotations)
        if ground_truth is None:
            raise ValueError("Selected dataset must provide matching real detection annotations")
        with torch.no_grad():
            seconds = []
            count = 0
            prediction_path = stage / "predictions.json"
            with prediction_path.open("w", encoding="utf-8") as predictions, (stage / "forward_timings.csv").open("w", newline="", encoding="utf-8") as timing:
                writer = csv.writer(timing)
                writer.writerow(("image_id", "file_name", "forward_seconds"))
                predictions.write("[\n")
                for index, image in enumerate(selected):
                    tensor, transform = preprocess(image_root / image["file_name"])
                    tensor = tensor.to(device)
                    if index == 0:
                        for _ in range(args.warmup):
                            model(tensor)
                    sync()
                    started = time.perf_counter()
                    raw = model(tensor)
                    sync()
                    elapsed = time.perf_counter() - started
                    writer.writerow((image["id"], image["file_name"], elapsed))
                    seconds.append(elapsed)
                    for category, corners, score in decode(raw, transform, image):
                        if category not in classes:
                            raise ValueError(f"Unexpected predicted class {category}.")
                        x1, y1, x2, y2 = map(float, corners)
                        score = float(score)
                        if not all(math.isfinite(value) for value in (x1, y1, x2, y2, score)):
                            raise ValueError("Non-finite detection received.")
                        if x2 <= x1 or y2 <= y1:
                            continue
                        row = dict(image_id=image["id"], category_id=category, bbox=[x1, y1, x2 - x1, y2 - y1], score=score)
                        if count:
                            predictions.write(",\n")
                        predictions.write(json.dumps(row, separators=(",", ":"), allow_nan=False))
                        count += 1
                    del raw, tensor
                    if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(selected):
                        print(f"{model_name}: {index + 1}/{len(selected)} images", flush=True)
                predictions.write("\n]\n")

        total = math.fsum(seconds)
        manifest = dict(
            schema="coco-bbox-inference/v1", model=model_name, dataset=config["id"], dataset_name=config["name"], split=config["split"],
            scope="full" if args.limit is None else "subset", device=str(device),
            annotations_sha256=sha256(annotation_path), predictions_sha256=sha256(prediction_path),
            categories=[dict(id=key, name=value) for key, value in sorted(classes.items())],
            completed_image_ids=[image["id"] for image in selected], prediction_count=count,
            timing=dict(warmup_iterations=args.warmup, total_forward_seconds=total,
                        average_forward_ms_per_image=1000 * total / len(seconds),
                        actual_timed_images=len(seconds),
                        scope="Synchronized original network forward; excludes reading, preprocessing, transfers, CPU NMS, scoring and saving"),
            math_settings=dict(dtype="float32", batch_size=1, tf32=False),
            dataset_manifest_sha256=sha256(config_path) if config_path.is_file() else None,
        )
        write_json(stage / "run.json", manifest)
        publish(stage, manifest, ground_truth, custom_annotations)
        stage.rename(output)
    print(output)
