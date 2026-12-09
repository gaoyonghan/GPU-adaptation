"""Score the same product boxes with the CVPR 2020 Retail-Vision evaluator."""

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


MODEL = Path(__file__).resolve().parent
ARCHIVE = MODEL / "official/densely_packed_eval_2020-02-06.zip"
ARCHIVE_SHA256 = "2db06f173154650e8a182ad9a905a7e3b7b8e21fd9c829f2367d946fa77a603f"
SOURCE_URL = (
    "https://raw.githubusercontent.com/retailvisionworkshop/retailvisionworkshop.github.io/"
    "9303b450077244fb8c7729717b67c2da6c807819/_data/densely_packed_eval_2020-02-06.zip"
)


def evaluate_threshold(threshold):
    from eval import eval_single_threshold

    value = float(eval_single_threshold(*INPUT, ovthresh=threshold))
    print(f"IoU {threshold:.2f}: AP {value:.9f}", flush=True)
    return value


def score(run):
    global INPUT

    source = run / "official_source"
    source.mkdir(exist_ok=True)
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA256
    with ZipFile(ARCHIVE) as archive:
        for name in ("eval.py", "utils.py"):
            (source / name).write_bytes(archive.read(name))
    sys.path.insert(0, str(source))
    from utils import read_boxes_file

    gt_images, gt_boxes, _ = read_boxes_file(str(run / "challenge_annotations.csv"), has_confidence=False)
    dt_images, dt_boxes, confidence = read_boxes_file(str(run / "challenge_predictions.csv"), has_confidence=True)
    INPUT = gt_images, gt_boxes, dt_images, dt_boxes, confidence
    # Each threshold is evaluated by the original code against the same ordered detections.
    thresholds = np.arange(0.5, 1, 0.05)
    with mp.get_context("fork").Pool(processes=5) as pool:
        per_threshold = pool.map(evaluate_threshold, thresholds)
    metrics = dict(AP=float(np.mean(per_threshold)), AP50=per_threshold[0])
    report = dict(metrics=metrics, AP_by_iou={f"{key:.2f}": val for key, val in zip(thresholds, per_threshold)},
                  images=len(set(gt_images)), ground_truth_boxes=len(gt_images), predictions=len(dt_images),
                  source=SOURCE_URL, source_sha256=ARCHIVE_SHA256)
    (run / "challenge_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    score(Path(sys.argv[1]))
