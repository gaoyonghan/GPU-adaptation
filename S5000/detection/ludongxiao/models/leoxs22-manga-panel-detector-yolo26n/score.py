"""Merge Manga109-s shards and score them with the project COCO evaluator."""
import argparse
import csv
import json
import math
from pathlib import Path
from shutil import copyfile
from statistics import mean
import sys

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, coco_evaluate, file_hash, read, write


def score(data, run, shards):
    source = data / "frame_text_coco_v2026.json"
    truth = read(source)
    images = truth["images"]
    image_ids = [row["id"] for row in images]
    records, predictions = [], []
    for shard in shards:
        with (shard / "prediction_records.jsonl").open() as stream:
            records.extend(json.loads(line) for line in stream)
    assert [(row["image_id"], row["file_name"]) for row in records] == [
        (image["id"], image["file_name"]) for image in images
    ]
    for row in records:
        predictions.extend(row["detections"])
    timing = [row["forward_seconds"] for row in records]
    assert all(value > 0 and math.isfinite(value) for value in timing)
    settings = [read(path / "inference_settings.json") for path in shards]
    scope = {
        "id": "Manga109-s-v2026", "split": "all-available-pages", "scope": "full",
        "evaluation_type": "all_available_pages", "ground_truth_tags": ["frame", "text"],
        "annotation_directory": "annotations", "publisher_reference_dataset": "Manga109-s",
        "publisher_validation_split_reproduced": False,
    }
    model = {"id": "leoxs22/manga-panel-detector-yolo26n"}
    bundle = run / "standardized_detection"
    bundle.mkdir()
    copyfile(source, bundle / "annotations.json")
    write(bundle / "predictions.json", predictions)
    files = ("annotations.json", "predictions.json")
    write(bundle / "protocol.json", dict(schema=COCO_SCHEMA, scoring_ready=True, evaluation=POLICY,
        model=model, dataset=scope, completed_image_ids=image_ids, prediction_count=len(predictions),
        artifact_sha256={name: file_hash(bundle / name) for name in files}))
    write(run / "inference_output.json", dict(state="completed", task="detection", scoring_ready=True,
        bundles=[bundle.name]))
    timing_fields = ("image_id", "file_name", "forward_seconds", "physical_device")
    with (run / "forward_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, timing_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    result = coco_evaluate(bundle)
    scores = result["metrics"]
    milliseconds = mean(timing) * 1000
    write(run / "run.json", dict(model=model["id"], dataset=scope, images=len(images),
        books=len({row["book"] for row in images}), annotations=len(truth["annotations"]),
        annotations_by_class={label["name"]: sum(row["category_id"] == label["id"] for row in truth["annotations"])
                              for label in truth["categories"]},
        unannotated_spreads=len(set(image_ids) - {a["image_id"] for a in truth["annotations"]}),
        weight=read(Path(__file__).resolve().parent / "weights/source.json"),
        devices=settings, average_forward_ms_per_image=milliseconds,
        AP=scores["AP"] * 100, AP50=scores["AP50"] * 100))
    summary = (
        f"{model['id']} | Manga109-s-v2026 (all available pages, frame and text) | MTT S5000\n"
        f"Images: {len(images)} | Frame and text boxes: {len(truth['annotations'])}\n"
        f"AP: {scores['AP'] * 100:.6f}%\n"
        f"AP50: {scores['AP50'] * 100:.6f}%\n"
        f"Mean synchronized forward: {milliseconds:.6f} ms/image\n"
    )
    (run / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    score(args.dataset, args.run, args.shards)
