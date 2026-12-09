"""Print six-decimal COCO, SKU-110K challenge and forward timing results."""

import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def summary(run):
    info = read(run / "run.json")
    coco = read(run / "standardized_detection/metrics.json")["metrics"]
    challenge = read(run / "challenge_metrics.json")["metrics"]
    report = "\n".join([
        "foduucom/product-detection-in-shelf-yolov8 | SKU-110K_fixed public test | MTT S5000 (MUSA)",
        f"Images: {info['timed_images']}",
        f"AP: {coco['AP'] * 100:.6f}%",
        f"AP50: {coco['AP50'] * 100:.6f}%",
        f"SKU-110K challenge AP: {challenge['AP'] * 100:.6f}%",
        f"SKU-110K challenge AP50: {challenge['AP50'] * 100:.6f}%",
        f"Mean synchronized model forward: {info['average_forward_ms_per_image']:.6f} ms/image",
    ]) + "\n"
    (run / "summary.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
