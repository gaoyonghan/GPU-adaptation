"""Run the pinned Ultralytics validator on COCO val2017 with Ascend forward."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from npu_runtime import device, register_nms

MODEL = Path(__file__).resolve().parents[2]
WEIGHT = 'ultralyticsplus/yolov8s/yolov8s.pt'
ANNOTATION_MEMBER = "annotations/instances_val2017.json"


def run(dataset, output, limit, batch, weights):
    import yaml
    from musa_forward_timing import ForwardTiming
    from ultralytics import YOLO
    from ultralytics.data.converter import convert_coco
    from ultralytics.utils import ROOT

    with ZipFile(dataset / "COCO2017/annotations_trainval2017.zip") as archive:
        annotation = json.loads(archive.read(ANNOTATION_MEMBER))
    images = sorted(annotation["images"], key=lambda row: row["id"])
    if len(images) != 5000:
        raise ValueError(f"Expected 5000 COCO validation images, got {len(images)}")
    selected = images[:limit] if limit else images
    ids = [row["id"] for row in selected]
    id_set = set(ids)
    output.mkdir(parents=True, exist_ok=False)
    (output / "expected_ids.json").write_text(json.dumps(ids))
    status = output / "status.json"
    metadata = {"state": "running", "device": "musa:0", "dtype": "float32",
                "batch": batch, "max_images": limit, "image_ids": ids}
    status.write_text(json.dumps(metadata, indent=2))
    try:
        target = device()
        nms_library = register_nms()
        with TemporaryDirectory(prefix="coco-", dir=output) as stage:
            staging = Path(stage)
            annotations = staging / "annotations"
            annotations.mkdir()
            subset = dict(annotation, images=selected, annotations=[
                row for row in annotation["annotations"] if row["image_id"] in id_set])
            (annotations / "instances_val2017.json").write_text(json.dumps(subset))
            converted = staging / "converted"
            convert_coco(labels_dir=annotations, save_dir=converted)
            image_root = converted / "images/val2017"
            image_root.mkdir(parents=True, exist_ok=True)
            with ZipFile(dataset / "COCO2017/val2017.zip") as archive:
                for row in selected:
                    name = row["file_name"]
                    (image_root / name).write_bytes(archive.read(f"val2017/{name}"))
            listing = staging / "val2017.txt"
            listing.write_text("".join(str(image_root / row["file_name"]) + "\n" for row in selected))
            config = yaml.safe_load((ROOT / "cfg/datasets/coco.yaml").read_text())
            config.pop("download", None)
            config.update(path=str(converted), train=str(listing), val=str(listing))
            yaml_path = staging / "data.yaml"
            yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))
            model = YOLO(str(weights))
            timing = ForwardTiming(target)
            model.model.register_forward_pre_hook(timing.start)
            model.model.register_forward_hook(timing.stop)
            checked = False

            def start_forward(validator):
                timing.pending = True

            model.add_callback("on_val_batch_start", start_forward)

            def check_scope(validator):
                nonlocal checked
                actual = sorted(int(Path(path).stem) for path in validator.dataloader.dataset.im_files)
                if not validator.is_coco or validator.seen != len(ids) or ids != actual:
                    raise RuntimeError("Validation image IDs differ from the selected COCO scope")
                checked = True
                (output / "native_metrics.json").write_text(json.dumps({
                    "metrics": validator.metrics.results_dict,
                    "speed_ms_per_image": validator.speed,
                }, default=float, indent=2))
                # Ultralytics evaluates predictions after on_val_end. Reuse the official COCO JSON.
                validator.data["path"] = staging

            model.add_callback("on_val_end", check_scope)
            model.val(data=str(yaml_path), split="val", imgsz=640, batch=batch, device=target,
                      conf=.001, iou=.7, max_det=300, half=False, rect=True, augment=False,
                      agnostic_nms=False, single_cls=False, workers=0, save_json=True,
                      plots=False, project=str(output.parent), name=output.name, exist_ok=True)
            timing.save(output / "timing.json")
            if not checked:
                raise RuntimeError("Ultralytics validator did not report image coverage")
            predictions = output / "predictions.json"
            if not predictions.exists():
                predictions.write_text("[]")
        metadata.update(state="smoke_complete" if limit else "complete", completed_images=len(ids))
    except BaseException as exc:
        metadata.update(state="failed", error=repr(exc))
        raise
    finally:
        status.write_text(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if not 0 <= args.max_images < 5000 or args.batch < 1:
        parser.error("Use 0 for the full dataset or 1–4999 for smoke, with a positive batch")
    dataset = (MODEL / json.loads((MODEL / "paths.json").read_text())["dataset_root"]).resolve()
    dataset = Path(os.environ.get("MODEL_DATASET_ROOT", dataset)).resolve()
    output = Path(os.environ["MODEL_OUTPUT_ROOT"]) / "native"
    run(dataset, output, args.max_images, args.batch, MODEL / "weights" / WEIGHT)


if __name__ == "__main__":
    main()
