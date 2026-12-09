"""Build the unified COCO bbox bundle and summarize synchronized shard timings."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, median
import sys

MODEL_DIR = Path(__file__).resolve().parent
PROJECT = MODEL_DIR.parents[3]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write

MODEL = "IDEA-Research/grounding-dino-base"
DATASET = PROJECT / "dataset/coco2017"
ANNOTATIONS = DATASET / "annotations/instances_val2017.json"


def aggregate(run):
    truth = read(ANNOTATIONS)
    bundle = run / "standardized_detection"
    bundle.mkdir()
    shutil.copyfile(ANNOTATIONS, bundle / "annotations.json")
    shards = sorted(path for path in run.glob("shard_*") if path.is_dir())
    timings, model_info = [], []
    prediction_path = bundle / "predictions.json"
    count = 0
    with prediction_path.open("w") as output:
        output.write("[\n")
        for shard in shards:
            model_info.append(read(shard / "model_info.json"))
            with (shard / "forward_timings.csv").open() as elapsed, (shard / "predictions.jsonl").open() as results:
                for row, line in zip(csv.DictReader(elapsed), results, strict=True):
                    batch = json.loads(line)
                    assert all(prediction["image_id"] == int(row["image_id"]) for prediction in batch)
                    timings.append(row)
                    if batch:
                        if count:
                            output.write(",\n")
                        output.write(line.strip()[1:-1])
                        count += len(batch)
        output.write("\n]\n")

    timings.sort(key=lambda row: int(row["image_id"]))
    ids = [int(row["image_id"]) for row in timings]
    assert ids == sorted(image["id"] for image in truth["images"])
    with (run / "forward_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)

    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, model=MODEL, evaluation=POLICY,
        dataset=dict(id="coco2017", name="Microsoft COCO 2017 Object Detection", split="val2017", scope="full"),
        completed_image_ids=ids, prediction_count=count,
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")},
    ))
    write(run / "inference_output.json", dict(
        state="completed", task="detection", scoring_ready=True, bundles=[bundle.name],
    ))
    elapsed_ms = [1000 * float(row["forward_seconds"]) for row in timings]
    write(run / "run.json", dict(
        model=MODEL, dataset="Microsoft COCO 2017 Object Detection", split="val2017", device="MTT S5000 (MUSA)",
        timed_images=len(timings), ground_truth_boxes=len(truth["annotations"]), prediction_count=count,
        batch_size=1, warmup_per_shard=model_info[0]["warmup"], dtype="float32", tf32=False,
        average_forward_ms_per_image=mean(elapsed_ms), median_forward_ms_per_image=median(elapsed_ms),
        timing_scope="Synchronized model forward including text and image backbones",
        physical_devices=[info["physical_device"] for info in model_info],
    ))
    info = {key: value for key, value in model_info[0].items() if key != "physical_device"}
    info["weight_sha256"] = file_hash(MODEL_DIR / "weights/model.safetensors")
    write(run / "model_info.json", info)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    aggregate(parser.parse_args().run)
