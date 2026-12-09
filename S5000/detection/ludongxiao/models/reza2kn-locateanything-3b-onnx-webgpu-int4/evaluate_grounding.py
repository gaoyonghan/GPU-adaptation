"""Publish query-level COCO bbox inputs and compute RefCOCO top-one accuracy."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parents[3]
sys.path.insert(0, str(PROJECT_DIR / "detection"))
from evaluate import COCO_SCHEMA, POLICY, coco_evaluate, file_hash, write

MODEL = "Reza2kn/LocateAnything-3B-ONNX-WebGPU-INT4"
DATASET = "jxu124/refcoco-benchmark"
SPLIT = "refcoco_unc_val"
REVISION = "2f2f892835bbf44b4db81f1c4ad6d46a3e9e4359"


def intersection_over_union(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    overlap = w * h
    return overlap / (aw * ah + bw * bh - overlap)


def evaluate(dataset, run, query_files):
    records = json.loads((dataset / f"{SPLIT}.json").read_text())
    expected = {
        query["sentence_id"]: (image, query) for image in records for query in image["queries"]
    }
    rows = [json.loads(line) for path in query_files for line in path.read_text().splitlines()]
    by_id = {row["sentence_id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != expected.keys():
        raise ValueError("Grounding outputs must cover each validation expression exactly once")
    images, annotations, predictions, overlaps, seconds = [], [], [], [], []
    with (run / "forward_timings.csv").open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["sentence_id", "coco_image_id", "vision_seconds", "language_seconds",
                          "forward_seconds", "output_tokens"])
        for image_id, (source_id, (image, query)) in enumerate(expected.items(), 1):
            row = by_id[source_id]
            if row["image_id"] != image["image_id"]:
                raise ValueError(f"Image ID mismatch for sentence {source_id}")
            width, height = image["width"], image["height"]
            elapsed = row["vision_seconds"] + row["language_seconds"]
            seconds.append(elapsed)
            timings.writerow([source_id, image["image_id"], row["vision_seconds"],
                              row["language_seconds"], elapsed, row["output_tokens"]])
            images.append(dict(id=image_id, file_name=image["file_name"], width=width, height=height))
            annotations.append(dict(
                id=image_id, image_id=image_id, category_id=1, bbox=query["bbox"],
                area=query["area"], iscrowd=query["iscrowd"],
            ))
            box = row["box_1000"]
            if box is None:
                overlaps.append(0.0)
                continue
            x1, y1, x2, y2 = box
            coord = [x1 * width / 1000, y1 * height / 1000,
                     (x2 - x1) * width / 1000, (y2 - y1) * height / 1000]
            predictions.append(dict(image_id=image_id, category_id=1, bbox=coord, score=row["score"]))
            overlaps.append(intersection_over_union(coord, query["bbox"]))

    bundle = run / "standardized_detection"
    bundle.mkdir()
    categories = [{"id": 1, "name": "referent"}]
    write(bundle / "annotations.json", dict(images=images, annotations=annotations, categories=categories))
    write(bundle / "predictions.json", predictions)
    protocol = dict(
        schema=COCO_SCHEMA, model=MODEL, scoring_ready=True, evaluation=POLICY,
        dataset=dict(id=DATASET, revision=REVISION, split=SPLIT, scope="full", unit="expression"),
        completed_image_ids=[row["id"] for row in images], prediction_count=len(predictions),
        confidence="Geometric mean of the four greedy coordinate-token softmax probabilities",
        artifact_sha256={
            filename: file_hash(bundle / filename) for filename in ("annotations.json", "predictions.json")
        },
    )
    write(bundle / "protocol.json", protocol)
    write(run / "inference_output.json", dict(state="completed", task="detection",
          scoring_ready=True, bundles=[bundle.name]))
    result = coco_evaluate(bundle)
    metrics = dict(
        images=len(records), expressions=len(rows), valid_boxes=len(predictions),
        accuracy_at_iou_0_5=mean(overlap >= 0.5 for overlap in overlaps),
        AP=result["metrics"]["AP"], AP50=result["metrics"]["AP50"],
        mean_forward_ms_per_expression=mean(seconds) * 1000,
    )
    write(run / "grounding_metrics.json", metrics)
    summary = "\n".join([
        f"{MODEL} | {DATASET} {SPLIT} | CPU vision + MTT S5000 MUSA language",
        f"Images: {metrics['images']} | Expressions: {metrics['expressions']}",
        f"RefCOCO Acc@0.5: {metrics['accuracy_at_iou_0_5'] * 100:.6f}%",
        f"Query-level AP: {metrics['AP'] * 100:.6f}%",
        f"Query-level AP50: {metrics['AP50'] * 100:.6f}%",
        f"Mean amortized vision + language forward: {metrics['mean_forward_ms_per_expression']:.6f} ms/expression",
    ]) + "\n"
    (run / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("queries", nargs="+", type=Path)
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "dataset/refcoco-benchmark")
    args = parser.parse_args()
    evaluate(args.dataset, args.run, args.queries)
