"""Run and publish VLM-FO1 detections using the author's prepared COCO prompts."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from coco_output import prepare_ground_truth, publish, read_json, sha256, write_json

MODEL = "omlab/VLM-FO1-3B-v01"
UPN = "cocoVal2017_with_upn_score_0.3_0.8.jsonl"


def enter_environment(root):
    if os.environ.get("DETECTION_ENV_READY") == str(root):
        return
    project = root.parents[3]
    conda = project.parent / "workspace/shared/miniconda3"
    environment = conda / "envs/ludongxiao_musa"
    shared_python = environment / "bin/python3.10"
    override = os.environ.get("DETECTION_PYTHON")
    python = Path(override).resolve(strict=True) if override else shared_python
    variables = dict(os.environ, DETECTION_ENV_READY=str(root), PYTHONDONTWRITEBYTECODE="1")
    if not override:
        overlay = root.parents[1] / "environment/.runtime/vlm-fo1-musa"
        if not overlay.is_dir():
            raise FileNotFoundError(overlay)
        variables["PYTHONPATH"] = os.pathsep.join(filter(None, (str(overlay), variables.get("PYTHONPATH"))))
    libraries = (python.parent.parent / "lib", conda / "lib", Path("/usr/local/musa/lib"))
    variables["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (*(str(p) for p in libraries if p.is_dir()), variables.get("LD_LIBRARY_PATH")))
    )
    os.execve(python, [str(python), "-u", *sys.argv], variables)


def load_coco(root):
    dataset = Path(os.environ.get("COCO2017_ROOT", root.parents[3] / "dataset/coco2017")).resolve(strict=True)
    annotation = dataset / "annotations/instances_val2017.json"
    source = read_json(annotation)
    return dataset, annotation, source, sorted(source["images"], key=lambda image: image["id"])


def load_proposals(path, images):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    proposals = {row["id"]: row for row in rows}
    if len(proposals) != len(rows) or set(proposals) != {image["id"] for image in images}:
        raise ValueError("Author proposals must cover exactly this COCO validation image inventory.")
    for image in images:
        row = proposals[image["id"]]
        boxes, scores = row["bbox_list"], row["score_list"]
        if image["file_name"] != row["image"] or not 0 < len(boxes) == len(scores) <= 100:
            raise ValueError(f"Invalid UPN proposals for image {image['id']}")
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box
            if not all(math.isfinite(value) for value in (*box, score)):
                raise ValueError("Non-finite UPN input")
            if x2 <= x1 or y2 <= y1 or not 0 <= score <= 1:
                raise ValueError(f"Invalid UPN coordinates or ranking score: {image['id']} {box}")
    return proposals


def inference(root, args, output, selected, dataset, proposals, classes):
    enter_environment(root)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    import torch

    from runtime import decode, open_model, prepare

    if args.device.startswith("musa"):
        import torch_musa
    device = torch.device(args.device)
    gpu = None if device.type == "cpu" else getattr(torch, device.type)
    if gpu is not None and not gpu.is_available():
        raise RuntimeError(f"Requested accelerator unavailable: {device}")
    torch.set_num_threads(2)
    tokenizer, model, processors = open_model(root, device)

    def synchronize():
        if gpu is not None:
            gpu.synchronize(device)

    timing = []
    predictions = []
    with (output / "generated_answers.jsonl").open("w", encoding="utf-8") as results, torch.inference_mode():
        for index, image in enumerate(selected):
            image_id = image["id"]
            row = proposals[image_id]
            path = dataset / "val2017" / image["file_name"]
            data = prepare(tokenizer, model, processors, path, row, device)
            if index == 0:
                for _ in range(args.warmup):
                    model.generate(**data)
            synchronize()
            started = time.perf_counter()
            answer = model.generate(**data)
            synchronize()
            duration = time.perf_counter() - started
            generated = answer[0, data["inputs"].shape[1]:]
            if generated.numel() == 0:
                raise ValueError(f"Generation returned no new token: {image_id}")
            text = tokenizer.decode(generated).strip()
            boxes, unknown, invalid = decode(text, row, classes)
            predictions.extend(boxes)
            timing.append((image_id, image["file_name"], duration))
            results.write(json.dumps({
                "image_id": image_id, "answer": text, "predictions": len(boxes),
                "new_tokens": generated.numel(), "unknown_category_regions": unknown, "invalid_region_indices": invalid,
                "hit_token_limit": generated.numel() == data["max_new_tokens"],
            }, ensure_ascii=False) + "\n")
            if (index + 1) in (1, len(selected)) or (index + 1) % 25 == 0:
                print(f"{index + 1}/{len(selected)} images, {len(boxes)} boxes, {duration:.2f}s, {generated.numel()} tokens", flush=True)
    return timing, predictions


def merge_shards(path, images, gt_hash, proposals_hash):
    timing, predictions, seen = [], [], set()
    answered = set()
    folders = sorted(path.glob("shard_*"))
    if not folders:
        raise ValueError("No completed shard directories found.")
    for folder in folders:
        record = read_json(folder / "run.json")
        if (
            record["scope"] != "shard" or record["model"] != MODEL
            or record["annotations_sha256"] != gt_hash or record["proposals_sha256"] != proposals_hash
        ):
            raise ValueError(f"Invalid shard inputs: {folder}")
        selected = set(record["completed_image_ids"])
        if not selected or selected.intersection(seen):
            raise ValueError(f"Duplicate or missing shard images: {folder}")
        seen.update(selected)
        prediction_file = folder / "predictions.json"
        if sha256(prediction_file) != record["predictions_sha256"]:
            raise ValueError(f"Predictions failed integrity check: {folder}")
        preds = read_json(prediction_file)
        assert len(preds) == record["prediction_count"] and all(row["image_id"] in selected for row in preds)
        predictions.extend(preds)
        with (folder / "forward_timings.csv").open(newline="", encoding="utf-8") as stream:
            rows = [(int(row["image_id"]), row["file_name"], float(row["forward_seconds"])) for row in csv.DictReader(stream)]
        assert sorted(row[0] for row in rows) == sorted(selected)
        timing.extend(rows)
        with (folder / "generated_answers.jsonl").open(encoding="utf-8") as stream:
            shard_answers = [json.loads(line)["image_id"] for line in stream]
        assert sorted(shard_answers) == sorted(selected)
        answered.update(shard_answers)
    if seen != answered or seen != {image["id"] for image in images}:
        raise ValueError("Shards do not cover all images in the validation set.")
    return sorted(timing), sorted(predictions, key=lambda row: row["image_id"])


def main(root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--merge-shards", type=Path, help="Merge completed shards into a full COCO run.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count or args.warmup < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid shard, sample count or warmup.")
    if args.limit is not None and (args.shard_count != 1 or args.merge_shards):
        parser.error("--limit is available for individual smoke runs.")
    if args.merge_shards is None:
        enter_environment(root)
    dataset, annotations, official, images = load_coco(root)
    if args.limit is not None and args.limit > len(images):
        parser.error("--limit exceeds the dataset length.")
    proposal_path = root / "inference/inputs" / UPN
    official_hash, proposals_hash = sha256(annotations), sha256(proposal_path)
    proposals = load_proposals(proposal_path, images)
    classes = {item["name"]: item["id"] for item in official["categories"]}
    scope = "full"
    selected = images
    if args.limit is not None:
        scope, selected = "subset", images[:args.limit]
    elif args.shard_count != 1:
        scope, selected = "shard", images[args.shard_index :: args.shard_count]
    if not selected:
        parser.error("Empty shard.")
    result_root = (root / "result").resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = (args.output_dir or (result_root / f"coco2017_val_{timestamp}")).resolve()
    if out == result_root or not out.is_relative_to(result_root) or out.exists():
        parser.error("Choose a new result directory under this model's result/ folder.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fo1-", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        if args.merge_shards:
            timing, predictions = merge_shards(args.merge_shards, images, official_hash, proposals_hash)
        else:
            timing, predictions = inference(root, args, stage, selected, dataset, proposals, classes)
        with (stage / "forward_timings.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image_id", "file_name", "forward_seconds"))
            writer.writerows(timing)
        prediction_path = stage / "predictions.json"
        write_json(prediction_path, predictions)
        total = math.fsum(row[2] for row in timing)
        record = dict(
            schema="coco-bbox-inference/v1", model=MODEL, dataset="coco2017_val", scope=scope,
            device=args.device, dtype="bfloat16", proposals="author UPN", proposals_sha256=proposals_hash,
            annotations_sha256=official_hash, predictions_sha256=sha256(prediction_path),
            categories=official["categories"], completed_image_ids=[row[0] for row in timing],
            prediction_count=len(predictions), timing=dict(
                average_forward_ms_per_image=1000 * total / len(timing), total_forward_seconds=total,
                warmup_iterations_per_worker=args.warmup,
            ),
        )
        write_json(stage / "run.json", record)
        if scope != "shard":
            cls = {key: name for name, key in classes.items()}
            publish(stage, record, prepare_ground_truth(cls, official, selected))
        stage.rename(out)
    print(out)
