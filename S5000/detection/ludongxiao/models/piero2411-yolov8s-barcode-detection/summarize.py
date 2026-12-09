"""Report the unified box metrics and synchronized forward timing to six decimals."""

import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def summarize(run):
    info = read(run / "run.json")
    metrics = read(run / "standardized_detection/metrics.json")["metrics"]
    report = "\n".join([
        "Piero2411/YOLOV8s-Barcode-Detection | Dynamsoft Verified Collection (synthetic images), external test | MTT S5000 (MUSA)",
        f"Images: {info['timed_images']}",
        f"AP: {metrics['AP'] * 100:.6f}%",
        f"AP50: {metrics['AP50'] * 100:.6f}%",
        f"Mean synchronized model forward: {info['average_forward_ms_per_image']:.6f} ms/image",
    ]) + "\n"
    (run / "summary.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
