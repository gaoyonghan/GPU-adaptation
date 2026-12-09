"""Combine the offline validation shards and score them with the project evaluator."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean
import sys

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, coco_evaluate, file_hash, read, write

MODEL = "wish44165/YOLOv12-BoT-SORT-ReID"
DATASET = "wish44165/StrongBaseline_YOLOv12-BoT-SORT-ReID"


def score(run, dataset):
    annotation = dataset / "annotations/instances_val.json"
    truth = read(annotation)
    bundle = run / "standardized_detection"
    bundle.mkdir(exist_ok=True)
    shutil.copyfile(annotation, bundle / "annotations.json")
    shards = sorted(run.glob("shard_*"))
    timings = []
    for shard in shards:
        if shard.is_dir():
            with (shard / "forward_timings.csv").open() as stream:
                timings.extend(csv.DictReader(stream))
    ids = [int(row["image_id"]) for row in timings]
    if ids != [image["id"] for image in truth["images"]]:
        raise ValueError("The completed shards do not cover the validation set in order")
    elapsed = [float(row["forward_seconds"]) for row in timings]
    with (run / "forward_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)

    predictions = 0
    prediction_file = bundle / "predictions.json"
    with prediction_file.open("w") as output:
        output.write("[\n")
        for shard in shards:
            if shard.is_dir():
                with (shard / "detections.jsonl").open() as stream:
                    for line in stream:
                        if predictions:
                            output.write(",\n")
                        output.write(line.rstrip("\n"))
                        predictions += 1
        output.write("\n]\n")
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, model=MODEL, scoring_ready=True, evaluation=POLICY,
        dataset=dict(id=DATASET, revision="9ec1785ff7a322743777c2185304ae01eac79953",
                     benchmark="Anti-UAV Challenge Track 3", split="val", scope="full"),
        prediction_count=predictions, completed_image_ids=ids,
        artifact_sha256={
            name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")
        },
    ))
    write(run / "inference_output.json", dict(state="completed", task="detection", scoring_ready=True,
          bundles=[bundle.name]))
    result = coco_evaluate(bundle)
    write(run / "evaluation_summary.json", dict(state="completed", task="detection",
          results=[dict(bundle=str(bundle.resolve()), metrics=result)]))
    write(run / "forward_summary.json", dict(
        device="MTT S5000", batch_size=1, warmup=20, images=len(ids),
        mean_forward_ms_per_image=1000 * mean(elapsed),
    ))
    summary = "\n".join([
        f"{MODEL} | Anti-UAV Track 3 val | MTT S5000 (MUSA)",
        f"Frames: {len(ids)} | Ground truth boxes: {len(truth['annotations'])}",
        f"AP: {result['metrics']['AP'] * 100:.6f}%",
        f"AP50: {result['metrics']['AP50'] * 100:.6f}%",
        f"Mean synchronized detector forward: {1000 * mean(elapsed):.6f} ms/frame",
    ]) + "\n"
    (run / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dataset", type=Path, default=PROJECT / "dataset/antiuav-track3")
    args = parser.parse_args()
    score(args.run, args.dataset)
