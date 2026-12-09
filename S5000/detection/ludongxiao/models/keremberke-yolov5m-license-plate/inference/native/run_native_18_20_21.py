"""YOLOv5 native plate validation on Ascend."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

MODEL = Path(__file__).resolve().parents[2]


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare(archive, temporary, limit):
    from ultralytics.data.converter import convert_coco

    assert sha(archive) == "2ec44d2f6d418a5ad30783bccd2d1883b45aca3baa02843ae5d2421796fe0c01"
    with ZipFile(archive) as zipped:
        annotation = json.loads(zipped.read("_annotations.coco.json"))
        assert (len(annotation["images"]), len(annotation["annotations"])) == (1765, 1840)
        selected = sorted(annotation["images"], key=lambda row: row["id"])[:limit or None]
        ids = {x["id"] for x in selected}
        inputs = temporary / "annotations"
        inputs.mkdir()
        # The original converter expects 1-based COCO IDs and produces class 0.
        converted = [dict(row, category_id=1) for row in annotation["annotations"] if row["image_id"] in ids]
        write(inputs / "instances_val.json", {
            **annotation, "images": [dict(x, file_name=f'{x["id"]}{Path(x["file_name"]).suffix}') for x in selected],
            "annotations": converted, "categories": [dict(row, id=1) for row in annotation["categories"]],
        })
        root = temporary / "data"
        convert_coco(labels_dir=str(inputs), save_dir=str(root), cls91to80=False)
        images = root / "images/val"
        images.mkdir(parents=True)
        listing = []
        hashes = {}
        for info in selected:
            image = images / f'{info["id"]}{Path(info["file_name"]).suffix}'
            image.write_bytes(zipped.read(info["file_name"]))
            label = root / "labels/val" / image.with_suffix(".txt").name
            hashes[str(info["id"])] = {"image": sha(image), "label": sha(label) if label.is_file() else None}
            listing.append(image)
    filelist = root / "val.txt"
    filelist.write_text("".join(f"{p}\n" for p in listing))
    config = root / "data.yaml"
    write(config, dict(path=str(root), train=str(filelist), val=str(filelist), nc=1, names=["license_plate"]))
    return config, ids, hashes


def validate(args, root, status):
    from importlib.metadata import version
    from npu_runtime import configure_yolov5, initialize, install_nms
    from matplotlib import get_data_path
    import shutil

    settings = root / "settings"
    settings.mkdir()
    # YOLO checks for a font even when plotting is disabled.
    shutil.copyfile(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf", settings / "Arial.ttf")
    os.environ["YOLOV5_CONFIG_DIR"] = str(root / "settings")
    os.environ["MPLCONFIGDIR"] = str(root / "matplotlib")
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    assert version("yolov5") == "7.0.14"
    device = initialize()
    library = install_nms()
    val = configure_yolov5()
    from yolov5.utils.callbacks import Callbacks
    archive = args.dataset_root / "license_plate_v1_valid/data/valid.zip"
    config, ids, hashes = prepare(archive, root, args.max_images)
    weight = MODEL / "weights/keremberke/yolov5m-license-plate/best.pt"
    seen, predictions = [], []
    callbacks = Callbacks()

    def image_end(pred, predn, path, names, image):
        val.save_one_json(predn, predictions, path, [0])

    def batch_end(batch_i, im, targets, paths, shapes, preds):
        if im.device != device or str(im.dtype) != "torch.float32":
            raise RuntimeError(f"Unexpected validator input {im.device}, {im.dtype}")
        seen.extend(int(Path(p).stem) for p in paths)

    callbacks.register_action("on_val_image_end", callback=image_end)
    callbacks.register_action("on_val_batch_end", callback=batch_end)
    _, _, _, times = val.run(data=str(config), weights=str(weight), batch_size=16, imgsz=640,
                              conf_thres=.001, iou_thres=.6, max_det=300, task="val", device=args.device,
                              workers=0, single_cls=False, augment=False, half=False, plots=False,
                              save_json=False, project=str(args.output_root.parent), name=args.output_root.name,
                              exist_ok=True, callbacks=callbacks)
    if len(seen) != len(ids) or set(seen) != ids:
        raise RuntimeError("Native validation coverage differs from the selected scope")
    write(args.output_root / "predictions.json", predictions)
    write(args.output_root / "expected_ids.json", seen)
    write(args.output_root / "timing.json", {
        "device": args.device, "scope": "synchronized native model forward, after warmup",
        "model_call_seconds": float(times[1]) * len(seen) / 1000, "native_ms_per_image": list(map(float, times)),
    })
    status.update(state="smoke_complete" if args.max_images else "complete", completed_images=len(seen),
                  device=str(device), dtype="float32", weight_sha256=sha(weight), dataset={ "input_sha256": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=10)
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error("--max-images must be nonnegative")
    args.output_root.mkdir(parents=True)
    status = {"state": "running", "sequence": 18}
    try:
        with TemporaryDirectory(prefix="ascend-yolov5m-") as temp:
            validate(args, Path(temp), status)
    except BaseException as exc:
        status.update(state="failed", error=repr(exc))
        raise
    finally:
        write(args.output_root / "status.json", status)


if __name__ == "__main__":
    main()
