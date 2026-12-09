"""Validate the FODUU AI YOLOv8s checkpoint on the fixed PlantDoc TEST subset."""

import argparse
import csv
import json
import os
from pathlib import Path
from shutil import copyfile
from statistics import mean
import sys
from time import perf_counter

import torch
import torch_musa
import torchvision
from ultralytics import __version__
from ultralytics.yolo.cfg import get_cfg
from ultralytics.yolo.engine import validator as engine
from ultralytics.yolo.v8.detect.val import DetectionValidator


MODEL = Path(__file__).resolve().parent
PROJECT = MODEL.parents[3]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


DEVICE = torch.device("musa:0")
WARMUP = 20
DATASET_ID = "plantdoc_object_detection_test"
DATASET = "PlantDoc Object Detection Dataset"


class MusaValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.elapsed = []
        self.model.register_forward_pre_hook(self.start_forward)
        self.model.register_forward_hook(self.finish_forward)

    def start_forward(self, model, args):
        if not self.elapsed:
            for _ in range(WARMUP):
                model.forward(*args)
        torch.musa.synchronize(DEVICE)
        self.started = perf_counter()

    def finish_forward(self, model, args, output):
        torch.musa.synchronize(DEVICE)
        self.elapsed.append(perf_counter() - self.started)

    def update_metrics(self, predictions, batch):
        self.seen_names.append(Path(batch["im_file"][0]).name)
        super().update_metrics(predictions, batch)


def nms_on_cpu(boxes, scores, threshold):
    return torchvision.ops.nms(boxes.cpu(), scores.cpu(), threshold).to(boxes.device)


def prepare(run, limit):
    root = PROJECT / "dataset" / DATASET_ID
    prepared = root / "shared_species"
    manifest = read(prepared / "provenance.json")
    names = {int(key): val for key, val in manifest["coverage"]["model_labels"].items()}
    selected = manifest["source_files"][:limit]
    wanted = {f"{row['image_id']}.png" for row in selected}
    truth = read(root / "annotations_shared_species_test.json")
    truth["images"] = [row for row in truth["images"] if row["file_name"] in wanted]
    image_ids = {row["file_name"]: row["id"] for row in truth["images"]}
    truth["annotations"] = [row for row in truth["annotations"] if row["image_id"] in image_ids.values()]
    assert wanted == image_ids.keys()
    assert len(truth["annotations"]) == sum(row["boxes"] for row in selected)

    workspace = run / "dataset"
    labels = workspace / "labels/test"
    labels.mkdir(parents=True)
    (workspace / "images").symlink_to(prepared / "images", target_is_directory=True)
    images = []
    for row in selected:
        stem = str(row["image_id"])
        image = workspace / "images/test" / (stem + ".png")
        label = prepared / "labels/test" / (stem + ".txt")
        assert file_hash(image) == row["image_sha256"]
        assert file_hash(label) == row["label_sha256"]
        copyfile(label, labels / label.name)
        images.append(str(image))
    (workspace / "test.txt").write_text("\n".join(images) + "\n")
    write(workspace / "data.yaml", dict(path=str(workspace), test="test.txt", train="test.txt", val="test.txt",
                                       names=list(names.values())))
    return truth, image_ids, names


def score_input(run, validator, truth, ids_by_name, options, limit):
    bundle = run / "standardized_detection"
    bundle.mkdir()
    predictions = [
        dict(row, image_id=ids_by_name[f"{row['image_id']}.png"])
        for row in validator.jdict
    ]
    physical = os.environ["MUSA_VISIBLE_DEVICES"]
    samples = sorted(
        (ids_by_name[file_name], file_name, seconds, physical)
        for file_name, seconds in zip(validator.seen_names, validator.elapsed, strict=True)
    )
    completed = [image_id for image_id, *_ in samples]
    assert completed == sorted(ids_by_name.values())
    elapsed_ms = [1000 * seconds for _, _, seconds, _ in samples]
    with (run / "forward_timings.csv").open("w", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(["image_id", "file_name", "forward_seconds", "physical_device"])
        out.writerows(samples)
    write(bundle / "annotations.json", truth)
    write(bundle / "predictions.json", predictions)
    source = read(MODEL / "weights/source.json")
    dataset = dict(id=DATASET_ID, name=DATASET, split="TEST", scope="smoke" if limit else "full",
                   subset="237-image fixed shared-species subset of PlantDoc TEST")
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, model=source["model"], dataset=dataset, evaluation=POLICY,
        completed_image_ids=completed, prediction_count=len(predictions),
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")},
    ))
    write(run / "model_info.json", dict(**source, ultralytics=__version__, torch=torch.__version__, options=options))
    write(run / "native_metrics.json", {key: float(val) for key, val in validator.metrics.results_dict.items()})
    write(run / "run.json", dict(
        model=source["model"], dataset=dataset, device=torch.musa.get_device_name(DEVICE), physical_device=physical,
        dtype="float32", batch_size=1, warmup=WARMUP, timed_images=len(samples), prediction_count=len(predictions),
        annotated_classes=len({ann["category_id"] for ann in truth["annotations"]}),
        average_forward_ms_per_image=mean(elapsed_ms),
    ))
    write(run / "inference_output.json", dict(
        state="completed", task="detection", scoring_ready=True, bundles=[bundle.name],
    ))


def main(run, limit):
    truth, ids_by_name, names = prepare(run, limit)
    torch.musa.set_device(DEVICE)
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    engine.select_device = lambda *_: DEVICE
    # TensorBoard and experiment trackers are unused during standalone validation.
    engine.callbacks.add_integration_callbacks = lambda _: None
    nms = torch.library.Library("torchvision", "IMPL", "PrivateUse1")
    nms.impl("nms", nms_on_cpu)
    options = dict(data=str(run / "dataset/data.yaml"), split="test", task="detect", mode="val",
                   imgsz=640, conf=0.001, iou=0.7, max_det=300, batch=1, workers=0, device="musa:0",
                   half=False, rect=True, augment=False, agnostic_nms=False, single_cls=False,
                   save_json=True, save_txt=False, plots=False, project=str(run.parent), name=run.name, exist_ok=True)
    validator = MusaValidator(args=get_cfg(overrides=options), save_dir=run)
    validator.seen_names = []
    validator(model=str(MODEL / "weights/best.pt"))
    assert validator.names == names
    score_input(run, validator, truth, ids_by_name, options, limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--limit", type=int, choices=(10,))
    args = parser.parse_args()
    main(args.run.resolve(), args.limit)
