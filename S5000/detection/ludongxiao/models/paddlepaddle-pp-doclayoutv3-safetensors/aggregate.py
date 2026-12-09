"""Prepare and score the project's seven-class OmniDocBench bbox evaluation."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys


MODEL_DIR = Path(__file__).resolve().parent
PROJECT = MODEL_DIR.parents[3]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write


CLASSES = ["title", "text", "abandon", "figure", "table", "isolate_formula", "formula_caption"]
GT_LABELS = {
    "page_number": "abandon", "header": "abandon", "footer": "abandon", "page_footnote": "abandon",
    "code_txt": "figure", "equation_caption": "formula_caption", "equation_isolated": "isolate_formula",
    "refernece": "text", "text_block": "text",
}
DATASET = dict(id="omnidocbench_eval", name="OmniDocBench v1.6", split="evaluation", scope="full",
               revision="aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec", layout_categories=CLASSES)
ANNOTATION_SHA = "a45cd84b04ad8b793e775089640e6b681209abea33ead54c1828ddca35fae496"
WEIGHT_SHA = "5ea422c6cc5fe759a47e1357c35639b58173508e025a3131cbe4b6ac59e2b85e"


def prepare(run, source):
    assert file_hash(source) == ANNOTATION_SHA, source
    categories = [dict(id=index, name=name) for index, name in enumerate(CLASSES, 1)]
    category_ids = {row["name"]: row["id"] for row in categories}
    images, annotations = [], []
    for image_id, page in enumerate(read(source), 1):
        info = page["page_info"]
        images.append(dict(id=image_id, file_name=Path(info["image_path"]).name,
                           width=info["width"], height=info["height"]))
        for region in page["layout_dets"]:
            native_label = region["category_type"]
            label = GT_LABELS.get(native_label, native_label)
            if label in category_ids:
                polygon = region["poly"]
                # Match OmniDocBench's pinned poly2bbox rule for rectangular annotations.
                left, right = sorted((polygon[0], polygon[2]))
                top, bottom = sorted((polygon[1], polygon[5]))
                width, height = right - left, bottom - top
                annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=category_ids[label],
                                        bbox=[left, top, width, height], area=width * height, iscrowd=0))

    assert (len(images), len(annotations)) == (1651, 30133)
    bundle = run / "standardized_detection"
    bundle.mkdir(parents=True)
    write(bundle / "annotations.json", dict(images=images, annotations=annotations, categories=categories))
    print(f"Prepared {len(images)} pages and {len(annotations)} ground-truth boxes.", flush=True)


def collect(run):
    bundle = run / "standardized_detection"
    truth = read(bundle / "annotations.json")
    timings, predictions, model_info = [], [], []
    for shard in sorted(path for path in run.glob("shard_*") if path.is_dir()):
        model_info.append(read(shard / "model_info.json"))
        with (shard / "forward_timings.csv").open(encoding="utf-8") as elapsed:
            with (shard / "predictions.jsonl").open(encoding="utf-8") as results:
                for row, line in zip(csv.DictReader(elapsed), results, strict=True):
                    batch = json.loads(line)
                    assert all(prediction["image_id"] == int(row["image_id"]) for prediction in batch)
                    timings.append(row)
                    predictions.extend(batch)

    timings.sort(key=lambda row: int(row["image_id"]))
    ids = [int(row["image_id"]) for row in timings]
    assert ids == [image["id"] for image in truth["images"]]
    predictions.sort(key=lambda row: row["image_id"])
    write(bundle / "predictions.json", predictions)
    with (run / "forward_timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)

    model = model_info[0]["model"]
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, model=model, evaluation=POLICY,
        dataset=DATASET, completed_image_ids=ids, prediction_count=len(predictions),
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")},
    ))
    write(run / "inference_output.json", dict(
        state="completed", task="detection", scoring_ready=True, bundles=[bundle.name],
    ))
    elapsed_ms = [1000 * float(row["forward_seconds"]) for row in timings]
    write(run / "run.json", dict(
        model=model, dataset=DATASET, device="MTT S5000 (MUSA)", source_annotation_sha256=ANNOTATION_SHA,
        timed_images=len(ids), ground_truth_boxes=len(truth["annotations"]), prediction_count=len(predictions),
        batch_size=1, warmup_per_shard=model_info[0]["warmup"], dtype="float32", tf32=False,
        average_forward_ms_per_image=mean(elapsed_ms), median_forward_ms_per_image=median(elapsed_ms),
        timing_scope="Synchronized full model forward, including layout, mask and reading-order heads",
        physical_devices=[info["physical_device"] for info in model_info],
    ))
    info = {key: value for key, value in model_info[0].items() if key != "physical_device"}
    info["weight_sha256"] = file_hash(MODEL_DIR / "weights/model.safetensors")
    assert info["weight_sha256"] == WEIGHT_SHA
    write(run / "model_info.json", info)


def summarize(run):
    result = read(run / "standardized_detection/metrics.json")
    timing = read(run / "run.json")
    scores, scope = result["metrics"], result["scope"]
    summary = "\n".join([
        f"{result['model']} | OmniDocBench v1.6 evaluation | MTT S5000 (MUSA)",
        f"Pages: {scope['images']} | Categories: {scope['categories']}",
        f"AP: {scores['AP'] * 100:.6f}%",
        f"AP50: {scores['AP50'] * 100:.6f}%",
        f"Mean synchronized model forward: {timing['average_forward_ms_per_image']:.6f} ms/page",
    ]) + "\n"
    (run / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "collect", "summarize"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.run, args.source)
    elif args.stage == "collect":
        collect(args.run)
    else:
        summarize(args.run)
