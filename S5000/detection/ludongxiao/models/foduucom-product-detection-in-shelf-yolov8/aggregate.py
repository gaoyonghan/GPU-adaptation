"""Merge the SKU-110K test shards and publish COCO and challenge inputs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

MODEL = Path(__file__).resolve().parent
PROJECT = MODEL.parents[3]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


DATA = PROJECT / "dataset/sku110k_test"
DATASET = "SKU-110K_fixed"


def annotations(run, selected):
    images = [dict(id=i, file_name=row["name"], width=row["width"], height=row["height"])
              for i, row in enumerate(selected, start=1)]
    ids = {image["file_name"]: image["id"] for image in images}
    boxes = []
    with (DATA / "annotations_test.csv").open(newline="") as source, (run / "challenge_annotations.csv").open("w", newline="") as target:
        out = csv.writer(target)
        for row in csv.reader(source):
            name, x1, y1, x2, y2, label, _, _ = row
            if name not in ids:
                continue
            assert label == "object"
            left, top, right, bottom = map(float, (x1, y1, x2, y2))
            width, height = right - left, bottom - top
            boxes.append(dict(id=len(boxes) + 1, image_id=ids[name], category_id=1, iscrowd=0,
                              bbox=[left, top, width, height], area=width * height))
            out.writerow(row)
    if len(selected) == 2936:
        assert len(boxes) == 431546
    return dict(images=images, annotations=boxes, categories=[dict(id=1, name="product")])


def collect(run, limit):
    manifest = read(MODEL / "dataset_manifest.json")
    selected = manifest[:limit]
    truth = annotations(run, selected)
    samples = []
    shards = sorted(path for path in run.glob("shard_*") if path.is_dir())
    for shard in shards:
        with (shard / "forward_timings.csv").open() as timing, (shard / "predictions.jsonl").open() as predicted:
            for row, line in zip(csv.DictReader(timing), predicted, strict=True):
                result = json.loads(line)
                assert result["image_id"] == int(row["image_id"])
                assert result["file_name"] == row["file_name"]
                samples.append((result["image_id"], row, result["boxes"]))
    samples.sort()
    image_ids = [image_id for image_id, _, _ in samples]
    assert image_ids == list(range(1, len(selected) + 1))
    assert [row["file_name"] for _, row, _ in samples] == [item["name"] for item in selected]

    predictions = []
    with (run / "challenge_predictions.csv").open("w", newline="") as challenge, (run / "forward_timings.csv").open("w", newline="") as timing:
        prediction_csv = csv.writer(challenge)
        timing_csv = csv.DictWriter(timing, fieldnames=["image_id", "file_name", "forward_seconds", "physical_device"])
        timing_csv.writeheader()
        for image_id, row, boxes in samples:
            timing_csv.writerow(row)
            for left, top, right, bottom, score in boxes:
                prediction_csv.writerow([row["file_name"], left, top, right, bottom, score])
                predictions.append(dict(image_id=image_id, category_id=1, score=score,
                                        bbox=[left, top, right - left, bottom - top]))

    bundle = run / "standardized_detection"
    bundle.mkdir()
    write(bundle / "annotations.json", truth)
    write(bundle / "predictions.json", predictions)
    model = read(MODEL / "weights/source.json")
    dataset = dict(id="sku110k_test", name=DATASET, split="test", scope="smoke" if limit else "full")
    write(bundle / "protocol.json", dict(schema=COCO_SCHEMA, scoring_ready=True, model=model["model"], dataset=dataset,
        evaluation=POLICY, completed_image_ids=image_ids, prediction_count=len(predictions),
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")}))
    info = [read(shard / "model_info.json") for shard in shards]
    write(run / "model_info.json", dict(**model, shards=info))
    durations = [1000 * float(row["forward_seconds"]) for _, row, _ in samples]
    write(run / "run.json", dict(
        model=model["model"], dataset=dataset, device=info[0]["device"], physical_devices=[item["physical_device"] for item in info],
        dtype=info[0]["dtype"], batch_size=1, warmup_per_shard=info[0]["warmup"], timed_images=len(durations),
        prediction_count=len(predictions), average_forward_ms_per_image=mean(durations),
    ))
    write(run / "inference_output.json", dict(state="completed", task="detection", scoring_ready=True, bundles=[bundle.name]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    collect(args.run, args.limit)
