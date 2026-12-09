"""Build and summarize the project COCO bbox evaluation bundle."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, median
import sys


PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


DATASET = dict(
    id="isfire-4", name="ISFire-4: Indoor Fire and Smoke Detection Dataset", split="test", scope="full",
    archive_sha256="fb90a9bfed10f3f00529e2a8d8c512d5f92d8d2e19baac8135e6bdb751722ce9",
    reference="https://doi.org/10.1371/journal.pone.0362869",
)


def collect(run, annotations):
    truth = read(annotations)
    bundle = run / "standardized_detection"
    bundle.mkdir()
    shutil.copyfile(annotations, bundle / "annotations.json")
    shards = sorted(path for path in run.glob("shard_*") if path.is_dir())

    timings, shard_info = [], []
    count = 0
    with (bundle / "predictions.json").open("w", encoding="utf-8") as prediction_stream:
        prediction_stream.write("[\n")
        for shard in shards:
            shard_info.append(read(shard / "model_info.json"))
            with (
                (shard / "forward_timings.csv").open(encoding="utf-8") as elapsed,
                (shard / "predictions.jsonl").open(encoding="utf-8") as predictions,
            ):
                for row, line in zip(csv.DictReader(elapsed), predictions, strict=True):
                    batch = json.loads(line)
                    assert all(item["image_id"] == int(row["image_id"]) for item in batch)
                    timings.append(row)
                    if batch:
                        if count:
                            prediction_stream.write(",\n")
                        prediction_stream.write(line.strip()[1:-1])
                        count += len(batch)
        prediction_stream.write("\n]\n")

    timings.sort(key=lambda row: int(row["image_id"]))
    ids = [int(row["image_id"]) for row in timings]
    assert ids == sorted(image["id"] for image in truth["images"]) and len(ids) == 703
    with (run / "forward_timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)

    model = shard_info[0]["model"]
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, model=model, evaluation=POLICY,
        dataset=DATASET, completed_image_ids=ids, prediction_count=count,
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")},
    ))
    write(run / "inference_output.json", dict(
        state="completed", task="detection", scoring_ready=True, bundles=[bundle.name],
    ))
    times_ms = [1000 * float(row["forward_seconds"]) for row in timings]
    write(run / "run.json", dict(
        model=model, dataset=DATASET, device="MTT S5000 (MUSA)", timed_images=len(timings),
        ground_truth_boxes=len(truth["annotations"]), prediction_count=count,
        batch_size=1, warmup_per_shard=shard_info[0]["warmup"], dtype="float32", tf32=False,
        average_forward_ms_per_image=mean(times_ms), median_forward_ms_per_image=median(times_ms),
        timing_scope="Synchronized full model forward only",
        physical_devices=[info["physical_device"] for info in shard_info],
    ))
    info = {key: value for key, value in shard_info[0].items() if key != "physical_device"}
    write(run / "model_info.json", info)


def summarize(run):
    result = read(run / "standardized_detection/metrics.json")
    timing = read(run / "run.json")
    scores, scope = result["metrics"], result["scope"]
    summary = "\n".join([
        f"{result['model']} | ISFire-4 test | MTT S5000 (MUSA)",
        f"Images: {scope['images']} | Categories: {scope['categories']}",
        f"AP: {scores['AP'] * 100:.6f}%",
        f"AP50: {scores['AP50'] * 100:.6f}%",
        f"Mean synchronized model forward: {timing['average_forward_ms_per_image']:.6f} ms/image",
    ]) + "\n"
    (run / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "summarize"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.run, args.annotations)
    else:
        summarize(args.run)
