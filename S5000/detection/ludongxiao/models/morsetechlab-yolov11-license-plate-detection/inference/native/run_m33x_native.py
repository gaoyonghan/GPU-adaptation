#!/usr/bin/env python3
"""M33 YOLO11x: original checkpoint-version validator on author v11 test split."""
import argparse
import hashlib
from importlib import import_module
from importlib.metadata import version as _package_version, PackageNotFoundError

def version(name):
    # Audit metadata is optional; actual framework imports still raise on failure.
    try:
        return _package_version(name)
    except PackageNotFoundError:
        return "not-installed-or-no-metadata"

import json
from pathlib import Path
import shutil
import tempfile
import os
import sys

def sha(path):
    from hashlib import file_digest
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n")

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1]
WEIGHT = MODEL / "weights/morsetechlab/yolov11-license-plate-detection/license-plate-finetune-v1x.pt"
WEIGHT_SHA = 'bf87430a3b2d0d0511a153a58eb73e97da6212861d258016cbad65a105068a14'
GT_SHA = '08d7d0b4b6405a17f897f71dc598176080b09ee4d9b656803b240ea88305fdda'
SPEC = {'sequence': 33, 'model_id': 'morsetechlab/yolov11-license-plate-detection', 'variant': 'x',
        'weight': str(WEIGHT), 'weight_sha256': WEIGHT_SHA, 'ultralytics_version': '8.3.123',
        'dataset': 'Roboflow License Plate Recognition v11', 'split': 'test',
        'images': 1020, 'boxes': 1085, 'dataset_relation': 'original_exact',
        'fidelity': 'reference_baseline', 'case_type': 'special',
        'special_tags': ['training_eval_overlap'],
        'entrypoint': 'ultralytics.YOLO(local_x_checkpoint).val',
        'default_parameters': {'imgsz': 640, 'batch': 16, 'dtype': 'float32', 'conf': .001,
                               'iou': .7, 'max_det': 300, 'rect': True, 'augment': False},
        'reference': {'AP': .7260, 'AP50': .9813, 'precision': .9893, 'recall': .9508},
        'reference_url': 'https://huggingface.co/morsetechlab/yolov11-license-plate-detection',
        'known_differences': ['Author acknowledges train/test contamination; do not interpret scores as clean generalization.',
                              'Checkpoint framework version matches the historical 8.3.123 validator. The accelerator backend is Ascend.',
                              'Exact author test command is not published; use native standalone val defaults with batch16 explicitly recorded.',
                              'COCO category1 License_Plate -> YOLO class0 via official converter; category0 is an unused parent with no boxes.',
                              'Preserve original images/boxes/test membership; do not deduplicate train/test to manufacture a match.']}


def prepare(args, temporary):
    from ultralytics.data.converter import convert_coco
    data = args.dataset_root / "roboflow_licenseplates_v11_test/test"
    path = data / "_annotations.coco.json"
    if sha(path) != GT_SHA or sha(WEIGHT) != WEIGHT_SHA:
        raise RuntimeError("Original annotation or YOLO11x checkpoint hash differs")
    annotation = json.loads(path.read_text())
    assert (len(annotation["images"]), len(annotation["annotations"])) == (1020, 1085)
    selected = sorted(annotation["images"], key=lambda info: info["id"])[:args.max_images or None]
    ids = {im["id"] for im in selected}
    seed = temporary / "annotations"
    seed.mkdir()
    write(seed/"instances_test.json", {
        **annotation, "images": [dict(im,file_name=f'{im["id"]}{Path(im["file_name"]).suffix}') for im in selected],
        "annotations": [row for row in annotation["annotations"] if row["image_id"] in ids],
    })
    root = temporary / "data"
    convert_coco(labels_dir=str(seed), save_dir=str(root), cls91to80=False)
    image_dir = root / "images/test"
    image_dir.mkdir()
    files = {}
    for im in selected:
        original = data / Path(im["file_name"]).name
        image = image_dir / f'{im["id"]}{original.suffix}'
        shutil.copyfile(original, image)
        label = root / "labels/test" / image.with_suffix(".txt").name
        files[str(image.relative_to(root))] = sha(image)
        files[str(label.relative_to(root))] = sha(label) if label.is_file() else None
    return root, selected, {"annotation_sha256": GT_SHA, "files_sha256": files}


def evaluate(args, temporary):
    import torch
    import yaml
    from npu_runtime import initialize, install_nms
    device = initialize()
    library = install_nms()
    os.environ["YOLO_CONFIG_DIR"] = str(temporary / "settings")
    os.environ["MPLCONFIGDIR"] = str(temporary / "matplotlib")
    config_dir = temporary / "settings"
    config_dir.mkdir()
    shutil.copyfile(MODEL / "resources/runtime/assets/fonts/Arial.ttf", config_dir / "Arial.ttf")
    from ultralytics import YOLO
    from ultralytics.engine import validator as validator_module
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils import ops
    from time import perf_counter

    assert version("ultralytics") == "8.3.123"

    def select(target, batch=None):
        if str(target) != "musa:0":
            raise ValueError(f"Expected musa:0, got {target}")
        return device

    class AscendProfile(ops.Profile):
        def time(self):
            torch.musa.synchronize(0)
            return perf_counter()

    class AscendValidator(DetectionValidator):
        def preprocess(self, batch):
            batch = super().preprocess(batch)
            if batch["img"].device != device or batch["img"].dtype != torch.float32:
                raise RuntimeError("Unexpected validator input device or dtype")
            return batch

    validator_module.select_device = select
    ops.Profile = AscendProfile
    root, chosen, prepared = prepare(args, temporary)
    ids = [im["id"] for im in chosen]
    run = args.output_root
    run.mkdir(parents=True)
    listing = temporary / 'test.txt'
    listing.write_text(''.join(str(root / 'images/test' / (str(im['id']) + Path(im['file_name']).suffix)) + '\n' for im in chosen))
    config = temporary / 'data.yaml'
    config.write_text(yaml.safe_dump({'path': str(root), 'train': str(listing), 'val': str(listing),
                                     'test': str(listing), 'names': {0: 'License_Plate'}}, sort_keys=False))
    options = dict(data=str(config), split='test', imgsz=640, conf=.001, iou=.7, max_det=300,
                   batch=16, device=args.device, half=False, rect=True, augment=False,
                   agnostic_nms=False, single_cls=False, workers=0, plots=False, save_json=True,
                   project=str(run.parent), name=run.name, exist_ok=True)
    protocol = dict(SPEC, prepared=prepared, options=options,
                    software={p: version(p) for p in ['ultralytics', 'torch', 'torchvision', 'numpy', 'Pillow',
                              'tqdm', 'pandas', 'seaborn', 'py-cpuinfo', 'torch-musa']},
                    code_sha256={m: sha(Path(import_module(m).__file__)) for m in ['ultralytics.engine.validator',
                                  'ultralytics.models.yolo.detect.val', 'ultralytics.data.augment', 'ultralytics.utils.metrics']})
    identity = {**protocol, 'options': {k:v for k,v in options.items() if k not in ['data', 'project', 'name', 'device']}}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    state = {'sequence': 33, 'variant': 'x', 'state': 'running', 'protocol': protocol, 'protocol_fingerprint': fingerprint}
    write(run / 'status.json', state)
    print(f'M33 X results: {run}', flush=True)
    try:
        model = YOLO(str(WEIGHT))
        assert model.ckpt['version'] == '8.3.123' and model.model.yaml['scale'] == 'x'
        assert model.names == {0: 'License_Plate'}
        write(run / 'checkpoint_metadata.json', {k:model.ckpt.get(k) for k in ['version','date']})
        seen = []
        captured = {}

        sys.path.insert(0, str(MODEL / "inference/output_format"))
        from detection import capture_yolo_ground_truth

        def capture(validator):
            capture_yolo_ground_truth(validator)
            actual = sorted(int(Path(p).stem) for p in validator.dataloader.dataset.im_files)
            assert actual == sorted(ids) and validator.seen == len(ids), 'Native loader coverage mismatch'
            assert not validator.is_coco, 'Use native custom-dataset metrics, not COCO protocol switching'
            seen.extend(actual); captured.update({k:float(v) for k,v in validator.metrics.results_dict.items()})
            write(run / 'native_options.json', vars(validator.args))
            write(run / 'timing.json', {
                'device': args.device, 'scope': 'synchronized native model forward, after warmup',
                'native_ms_per_image': validator.speed,
                'model_call_seconds': validator.speed['inference'] * len(ids) / 1000,
            })

        model.add_callback('on_val_end', capture)
        model.val(validator=AscendValidator, **options)
        assert len(seen) == len(set(seen)) == len(ids) and captured
        pred_file = run / 'predictions.json'
        if not pred_file.exists():
            write(pred_file, [])
        predictions = json.loads(pred_file.read_text())
        assert set(p['image_id'] for p in predictions) <= set(ids)
        write(run / 'expected_ids.json', seen)
        full = not args.max_images
        state.update(state='complete' if full else 'smoke_complete', completed_images=len(ids))
        print(f'M33 X completed, full={full}: {run}', flush=True)
    except BaseException as exc:
        state.update(state='failed', error=repr(exc)); raise
    finally:
        write(run / 'status.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=10)
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error("--max-images must be nonnegative")
    with tempfile.TemporaryDirectory(prefix="ascend-yolo11x-") as temp:
        evaluate(args, Path(temp))


if __name__ == "__main__":
    main()
