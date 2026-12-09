"""Report the PlantDoc COCO box scores and mean synchronized forward time."""

import json
from pathlib import Path
import sys


def main(run):
    run_info = json.loads((run / "run.json").read_bytes())
    scores = json.loads((run / "standardized_detection/metrics.json").read_bytes())["metrics"]
    summary = "\n".join([
        "foduucom/plant-leaf-detection-and-classification | PlantDoc Object Detection Dataset TEST, shared species | MTT S5000 (MUSA)",
        f"Images: {run_info['timed_images']}",
        f"AP: {scores['AP'] * 100:.6f}%",
        f"AP50: {scores['AP50'] * 100:.6f}%",
        f"Mean synchronized model forward: {run_info['average_forward_ms_per_image']:.6f} ms/image",
    ]) + "\n"
    (run / "summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
