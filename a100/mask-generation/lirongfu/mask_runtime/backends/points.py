from __future__ import annotations

import json
import os
from pathlib import Path


def encode_mask(mask):
    import numpy as np
    from pycocotools import mask as masks

    rle = masks.encode(np.asfortranarray(mask, dtype=np.uint8))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def completed_records(path):
    """Recover only a truncated final JSONL line; never ignore invalid rows."""
    ids = set()
    if not path.exists():
        return ids
    with path.open("rb+") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.seek(start)
                stream.truncate()
                break
            record = json.loads(line)
            key = str(record["sample_id"])
            if key in ids:
                raise ValueError(f"Duplicate cached sample {key}")
            ids.add(key)
    return ids


def point_groups(data, name, maximum):
    """Original LVIS interior points or original SA-1B provided point prompts."""
    count = 0
    if name == "SA-1B-val":
        for file in sorted(data.rglob("sa_*.json")):
            image = file.with_suffix(".jpg")
            if not image.is_file():
                continue
            rows = []
            for index, annotation in enumerate(
                json.loads(file.read_text()).get("annotations", [])
            ):
                if not annotation.get("point_coords"):
                    continue
                rows.append(
                    {
                        "sample_id": f"{file.stem}:{index}",
                        "image": str(image.relative_to(data)),
                        "point": annotation["point_coords"][0],
                        "original": {
                            "annotation_file": str(file.relative_to(data)),
                            "annotation_index": index,
                        },
                    }
                )
                count += 1
                if maximum and count >= maximum:
                    break
            if rows:
                yield rows
            if maximum and count >= maximum:
                return
    else:
        from urllib.parse import urlparse

        import cv2
        import numpy as np
        from pycocotools.coco import COCO

        coco = COCO(str(data / "annotations/lvis_v1_val.json"))
        for image_id in sorted(coco.getImgIds()):
            info = coco.imgs[image_id]
            if info.get("coco_url"):
                url = Path(urlparse(info["coco_url"]).path)
                image = Path(url.parent.name) / url.name
            else:
                image = Path("val2017") / info.get("file_name", f"{image_id:012d}.jpg")
            if not (data / image).is_file():
                raise FileNotFoundError(data / image)
            rows = []
            for annotation in coco.imgToAnns[image_id]:
                if annotation.get("iscrowd", False):
                    continue
                truth = coco.annToMask(annotation).astype(np.uint8)
                if not truth.any():
                    continue
                (y, x) = np.unravel_index(
                    cv2.distanceTransform(truth, cv2.DIST_L2, 5).argmax(), truth.shape
                )
                rows.append(
                    {
                        "sample_id": str(annotation["id"]),
                        "image": str(image),
                        "point": [int(x), int(y)],
                        "original": {"annotation_id": annotation["id"]},
                    }
                )
                count += 1
                if maximum and count >= maximum:
                    break
            if rows:
                yield rows
            if maximum and count >= maximum:
                return


def run_points(runtime, args, metric):
    MODEL_SPEC = runtime.context.spec
    import torch
    from PIL import Image
    from tqdm.auto import tqdm

    name = MODEL_SPEC["dataset"]
    data = runtime.data[name]
    path = runtime.result / "predictions.jsonl"
    done = completed_records(path)
    expected = (
        min(args.max_samples, MODEL_SPEC["count"])
        if args.max_samples
        else MODEL_SPEC["count"]
    )
    runtime.expected_timing_count = expected
    if MODEL_SPEC["backend"].endswith("onnx"):
        manifest = runtime.work / "point_manifest.jsonl"
        with manifest.open("w") as stream:
            count = 0
            for group in point_groups(data, name, args.max_samples):
                for item in group:
                    stream.write(json.dumps(item) + "\n")
                    count += 1
            if count != expected:
                raise ValueError(f"Prepared dataset has {count}/{expected} instances")
        from contextlib import closing

        from ..node_predictor import NodePredictor

        with closing(NodePredictor(runtime)) as predictor:
            predictor.infer(data, manifest, path, args.batch_size)
        (seconds, measured) = (0.0, 0)
        for row in metric.jsonl_records(path, expected):
            if "forward_latency_s" in row:
                seconds += row["forward_latency_s"]
                measured += 1
        if measured == expected:
            runtime.forward_journal.put("onnx:instances", seconds, measured)
        else:
            runtime.timing_complete = False
    else:
        from ..predictors import SamPredictor

        predictor = SamPredictor(runtime)
        timer = runtime.forward_timing
        with (
            path.open("a", buffering=1) as stream,
            torch.inference_mode(),
            tqdm(total=expected, initial=len(done), unit="instance") as progress,
        ):
            for group in point_groups(data, name, args.max_samples):
                pending = [item for item in group if item["sample_id"] not in done]
                if not pending:
                    continue
                timer.seconds = 0.0
                with Image.open(data / group[0]["image"]) as image:
                    inputs, embeddings = predictor.image_embedding(image.convert("RGB"))
                encoder_seconds = timer.seconds
                for offset in range(0, len(pending), args.batch_size):
                    batch = pending[offset : offset + args.batch_size]
                    timer.seconds = 0.0
                    masks = predictor.points(
                        inputs, embeddings, [item["point"] for item in batch]
                    )
                    elapsed_forward = timer.seconds + encoder_seconds
                    for item, mask in zip(batch, masks):
                        stream.write(
                            json.dumps(
                                {
                                    "sample_id": item["sample_id"],
                                    "original": item["original"],
                                    "prediction": encode_mask(mask),
                                    "forward_latency_s": elapsed_forward / len(batch),
                                }
                            )
                            + "\n"
                        )
                        done.add(item["sample_id"])
                    stream.flush()
                    os.fsync(stream.fileno())
                    encoder_seconds = 0.0
                    progress.update(len(batch))
        del predictor
        (seconds, measured) = (0.0, 0)
        for row in metric.jsonl_records(path, expected):
            if "forward_latency_s" in row:
                seconds += row["forward_latency_s"]
                measured += 1
        if measured == expected:
            runtime.forward_journal.put("pytorch:instances", seconds, measured)
        else:
            runtime.timing_complete = False
    return metric.point_records(path, data, name, expected)
