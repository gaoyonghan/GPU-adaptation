
"""Launch the archived native protocol using the S5000 MUSA runtime."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def option(arguments, name, value):
    if name in arguments:
        arguments[arguments.index(name) + 1] = value


def launch(args):
    model = args.model.resolve()
    config = read(model / "inference/entrypoint.json")
    project = model.parents[3]
    runtime = Path(os.environ.get("DETECTION_RUNTIME", model.parents[1] / "environment/.runtime"))
    conda_env = Path(sys.prefix)
    dataset = args.dataset_root
    cache = Path(os.environ.get("DETECTION_CACHE_ROOT", model / ".musa"))
    args.run.mkdir(parents=True, exist_ok=args.score_only)
    opts = dict(os.environ)
    opts.update(MUSA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", TOKENIZERS_PARALLELISM="false",
                TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                MODEL_OUTPUT_ROOT=str(args.run), MODEL_DATASET_ROOT=str(dataset),
                YOLO_CONFIG_DIR=str(cache / "ultralytics"), MPLCONFIGDIR=str(cache / "matplotlib"),
                BENCH_UNIFIED_SCORING="1", BENCH_SCORING_CAPTURE_ROOT=str(args.run / "scoring_inputs"),
                LD_LIBRARY_PATH=":".join([str(conda_env/"lib"), str(conda_env.parents[1]/"lib"), "/usr/local/musa/lib", *filter(None, [os.environ.get("LD_LIBRARY_PATH")])]),
                TMPDIR=str(cache))
    Path(opts["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    for directory in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
        Path(opts[directory]).mkdir(parents=True, exist_ok=True)
    sequence = config["sequence"]
    ultralytics = runtime / ("ultralytics-8.3.228-cpuvision" if sequence in (12, 33, 16, 37, 48, 41) else "ultralytics-8.4.113-cpuvision")
    if sequence == 33:
        ultralytics = runtime / "ultralytics-8.3.123-bucket"
    if sequence == 47:
        ultralytics = runtime / "ultralytics-8.0.43-bucket"
    paths = [model / "inference/native", ultralytics, runtime/"transformers-4.51.3-timm-cpuvision",
             runtime/"ultralytics-8.4.113-cpuvision", runtime/"onnx-1.18.0-ort-1.22.1-cpuvision",
             runtime/"yolov5-v7.0-cpuvision", runtime/"lvis-0.5.3"]
    if sequence in (18, 45, 47, 60):
        paths.insert(1, runtime / "bucket-legacy-hub")
    if sequence in (18, 45, 60):
        wheel_version = "npu-yolov507006" if sequence == 60 else "npu-yolov507014"
        paths.append(Path("/mnt/afs/lijianxu/env/gaoyonghan/detection") / wheel_version)
    if sequence == 47:
        paths.append(Path("/mnt/afs/lijianxu/env/gaoyonghan/detection/npu-ultralytics8043"))
    if sequence == 23:
        source = (model / "resources/runtime/assets/workspace/official_sources/object_detection/yoloe")
        paths[1:1] = [source, source / "third_party/ml-mobileclip", source / "third_party/CLIP"]
        paths.append(runtime / "yoloe-musa-deps")
    if sequence == 55:
        paths.append(runtime / "faceperson-bucket-deps")
    if sequence == 70:
        opts["OWL_SCENIC_PREPROCESS_ROOT"] = str(runtime / "owlvit-scenic-cpu-preprocess")
    if sequence == 30:
        paths.append(runtime / "fashion-batch8-deps")
    if sequence == 40:
        paths.append(runtime / "onnx2torch-1.5.15")
    opts["PYTHONPATH"] = ":".join([*map(str, paths), *filter(None, [os.environ.get("PYTHONPATH")])])
    opts["LEGACY_ULTRALYTICS_ROOT"] = str(ultralytics)
    replace = {"__PYTHON__": sys.executable, "__MODEL_ROOT__": str(model), "__DATASET_ROOT__": str(dataset),
               "__OUTPUT_ROOT__": str(args.run), "cuda:0": "musa:0", "npu:0": "musa:0"}
    for cmd in ([] if args.score_only else config["commands"]):
        argv = cmd["arguments"]
        for old, new in replace.items():
            argv = [value.replace(old, new) for value in argv]
        argv = [sys.executable, str(Path(__file__).with_name("musa_entry.py")), *argv[1:]]
        option(argv, "--phase", args.phase)
        if sequence == 16 and "--max-images" not in argv:
            argv.extend(["--max-images", "0"])
        if args.phase == "smoke":
            option(argv, "--max-images", "16" if sequence == 30 else "10")
            if sequence == 41:
                argv.append("--smoke")
            elif "--max-images" not in argv and "--phase" not in argv:
                argv.extend(["--max-images", "10"])
        if args.image_range:
            start, stop = args.image_range
            argv.extend(["--image-start", str(start), "--image-stop", str(stop)])
        subprocess.run(argv, cwd=model / "inference/native", env=opts, check=True)
    if args.image_range or args.native_only:
        return
    subprocess.run([sys.executable, str(model / "inference/prepare.py"), "--run-dir", str(args.run),
                    "--phase", args.phase], cwd=model, env=opts, check=True)
    subprocess.run([sys.executable, str(project / "detection/evaluate.py"), "--run-dir", str(args.run)],
                   cwd=project, env=opts, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("gpu", type=int)
    parser.add_argument("phase", choices=("smoke", "full"))
    parser.add_argument("--image-range", type=int, nargs=2, metavar=("START", "STOP"))
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--dataset-root", type=Path, default=Path("/mnt/afs/lijianxu/dataset"))
    launch(parser.parse_args())

