"""Run the original YOLOv10 COCO validator on Ascend."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

MODEL = Path(__file__).resolve().parents[2]
ENTRY = json.loads((MODEL / "inference/entrypoint.json").read_text())
ARCHIVES = "COCO2017"
ANNOTATION_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def prepare(dataset_root, temporary, limit, source):
    import yaml
    from ultralytics.data.converter import convert_coco

    with ZipFile(dataset_root / ARCHIVES / "annotations_trainval2017.zip") as archive:
        raw_annotations = archive.read("annotations/instances_val2017.json")
    if sha256(raw_annotations).hexdigest() != ANNOTATION_SHA256:
        raise RuntimeError("Original COCO annotation hash differs")
    annotation = json.loads(raw_annotations)
    if (len(annotation["images"]), len(annotation["annotations"]), len(annotation["categories"])) != (5000, 36781, 80):
        raise RuntimeError("Unexpected COCO val2017 scope")
    selected = sorted(annotation["images"], key=lambda item: item["id"])[:limit or None]
    ids = [item["id"] for item in selected]
    selected_ids = set(ids)
    converter_input = temporary / "annotations"
    converter_input.mkdir()
    write(converter_input / "instances_val2017.json", {
        **annotation, "images": selected, "annotations": [
            row for row in annotation["annotations"] if row["image_id"] in selected_ids
        ],
    })
    root = temporary / "coco"
    convert_coco(labels_dir=str(converter_input), save_dir=str(root))
    target = root / "images/val2017"
    target.mkdir(parents=True)
    inputs = {}
    image_paths = []
    with ZipFile(dataset_root / ARCHIVES / "val2017.zip") as archive:
        for item in selected:
            name = Path(item["file_name"]).name
            image = target / name
            image.write_bytes(archive.read("val2017/" + name))
            label = root / "labels/val2017" / image.with_suffix(".txt").name
            inputs[str(item["id"])] = {"image_sha256": digest(image),
                                        "label_sha256": digest(label) if label.is_file() else None}
            image_paths.append(image)
    listing = root / "val2017.txt"
    listing.write_text("".join(str(name) + "\n" for name in image_paths))
    names = yaml.safe_load((source / "ultralytics/cfg/datasets/coco.yaml").read_text())["names"]
    config = root / "data.yaml"
    config.write_text(yaml.safe_dump({"path": str(root), "train": str(listing), "val": str(listing),
                                      "names": names}, sort_keys=False))
    return config, ids, inputs


def validate(args, state, temporary):
    from model_source import load, SOURCE_ROOT, REVISION
    from npu_runtime import initialize, select_device, use_npu_profile

    device = initialize()
    # Keep framework settings and dataset caches within the temporary workspace.
    config_dir = temporary / "settings"
    config_dir.mkdir()
    shutil.copyfile(MODEL / "resources/runtime/assets/fonts/Arial.ttf", config_dir / "Arial.ttf")
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    ultralytics = load()
    from ultralytics.engine import validator as validator_module
    from ultralytics.models.yolov10.val import YOLOv10DetectionValidator

    validator_module.select_device = select_device
    use_npu_profile()

    class AscendValidator(YOLOv10DetectionValidator):
        def preprocess(self, batch):
            batch = super().preprocess(batch)
            if batch["img"].device != device:
                raise RuntimeError(f"Unexpected validator input device: {batch['img'].device}")
            return batch

        def eval_json(self, stats):
            # The project evaluator scores the unchanged native COCO JSON.
            return stats

    config, ids, inputs = prepare(args.dataset_root, temporary, args.max_images, SOURCE_ROOT / "yolov10")
    weight = MODEL / "weights" / ENTRY["model_id"] / args.checkpoint
    if weight.suffix == ".safetensors":
        model = ultralytics.YOLOv10.from_pretrained(str(weight.parent), local_files_only=True, strict=True)
    else:
        model = ultralytics.YOLOv10(str(weight))

    def capture(validator):
        actual = sorted(int(Path(p).stem) for p in validator.dataloader.dataset.im_files)
        if actual != ids or not validator.is_coco or validator.seen != len(ids):
            raise RuntimeError("Native validator did not process the selected COCO images")
        write(args.output_root / "expected_ids.json", actual)
        write(args.output_root / "timing.json", {
            "device": "musa:0", "scope": "Synchronized native validator forward, after warmup",
            "evaluated_images": len(ids), "native_ms_per_image": validator.speed,
            "model_call_seconds": validator.speed["inference"] * len(ids) / 1000,
        })

    state.update(model_id=ENTRY["model_id"], device="musa:0", dtype="float32", batch_size=args.batch,
                 source_revision=REVISION, checkpoint_sha256=digest(weight),
                 dataset={"annotation_sha256": ANNOTATION_SHA256, "image_ids": ids, "input_sha256": inputs})
    write(args.output_root / "status.json", state)
    model.add_callback("on_val_end", capture)
    model.val(validator=AscendValidator, data=str(config), split="val", imgsz=640, conf=.001,
              max_det=300, batch=args.batch, device=args.device, half=False, rect=True, augment=False,
              workers=0, save_json=True, plots=False, project=str(args.output_root.parent),
              name=args.output_root.name, exist_ok=True)
    if not (args.output_root / "expected_ids.json").is_file():
        raise RuntimeError("Missing native inference coverage")
    predictions = args.output_root / "predictions.json"
    if not predictions.exists():
        write(predictions, [])
    state.update(state="smoke_complete" if args.max_images else "complete", completed_images=len(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-images", type=int, default=10)
    args = parser.parse_args()
    if args.batch < 1 or args.max_images < 0:
        parser.error("Invalid batch or image limit")
    args.output_root.mkdir(parents=True, exist_ok=False)
    state = {"state": "running", "sequence": ENTRY["sequence"], "max_images": args.max_images}
    try:
        with TemporaryDirectory(prefix="yolov10-val-") as temp:
            validate(args, state, Path(temp))
    except BaseException as exc:
        state.update(state="failed", error=repr(exc))
        raise
    finally:
        write(args.output_root / "status.json", state)


if __name__ == "__main__":
    main()
