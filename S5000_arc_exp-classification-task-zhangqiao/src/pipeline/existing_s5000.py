"""Run the model's existing S5000 Python inference and preserve its scoring bundle."""
import json
import os
import subprocess
import sys
from pathlib import Path


def run(config, recipe, args):
    model = Path(args.model_path or config["model_path"])
    output = args.output
    if output is None:
        raise ValueError("Existing S5000 models require --output pointing to a new run directory")
    if args.phase == "smoke" and not args.max_images:
        raise ValueError("A smoke run requires --max-images")

    dataset = Path(config["input"]["image_dir"])
    batch = str(config["runtime"]["batch_size"])
    profile = recipe["profile"]
    limit = str(args.max_images) if args.max_images else None
    command = [sys.executable, "-B"]
    environment = os.environ.copy()
    if profile == "runner":
        command += [
            str(model / "inference/s5000/musa_inference.py"),
            str(model), str(dataset), str(output), "--batch-size", batch,
        ]
        if limit:
            command += ["--max-samples", limit]
    else:
        command += [
            str(model / "inference.py"), "--device", "musa:0", "--output-root", str(output),
        ]
        if profile == "direct":
            environment["CLASSIFICATION_DATASET_ROOT"] = str(dataset)
            command += ["--batch-size", batch]
            if limit:
                command += ["--max-images", limit]
        elif profile in {"imagenet", "directory", "deit"}:
            image_root = dataset if profile == "directory" else dataset / "val"
            command += ["--dataset", str(image_root), "--runtime", "native", "--phase", args.phase]
            if profile != "directory":
                command += ["--manifest", str(dataset / "hf_labels.csv"),
                            "--synsets", str(dataset / "imagenet1k_synsets.txt")]
            if profile == "deit":
                command += ["--model-dir", str(model / "weights")]
            else:
                command += ["--batch-size", batch]
            if limit:
                command += ["--limit", limit]
        else:
            raise ValueError(f"Unknown S5000 inference profile: {profile}")
    subprocess.run(command, cwd=model, env=environment, check=True)
    manifest = json.loads((output / "inference_output.json").read_text(encoding="utf-8"))
    if manifest.get("state") != "completed" or not manifest.get("bundles"):
        raise ValueError(f"Inference did not produce a completed scoring bundle: {output}")
