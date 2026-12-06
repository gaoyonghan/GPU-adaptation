#!/usr/bin/env python3
"""Model-local conversion: native predictions -> standardized bundle."""
import argparse
import json
from pathlib import Path

MODEL = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(MODEL / "inference/output_format"))
import classification as fmt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--categories", type=Path, required=True)
    args = ap.parse_args()
    run = args.run_dir.resolve()
    status = json.loads((run / "status.json").read_text())
    if status.get("state") != "completed":
        raise SystemExit("native run incomplete")
    categories = json.loads(args.categories.read_text())["categories"]
    rows = [json.loads(line) for line in (run / "predictions.jsonl").open(encoding="utf-8")]
    annotation = dict(schema="model-eval/classification-annotations/v1", categories=categories,
                      samples=[dict(sample_id=r["sample_id"], label=r["target"]) for r in rows])
    predictions = [dict(sample_id=r["sample_id"], prediction=r["prediction"], topk=r["topk"],
                        scores=r["topk_scores"]) for r in rows]
    protocol = fmt.publish(run / "standardized_classification", annotation, predictions, dict(
        model=dict(model_id=status.get("model")),
        dataset=status.get("dataset"),
        selection=dict(selected_images=len(rows), expected_images=status.get("expected_images"))))
    manifest = dict(task="classification", phase=json.loads((run / "inference_output.json").read_text())["phase"], state="completed",
                    bundles=["standardized_classification"], protocol=protocol["schema"])
    (run / "inference_output.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"state": "completed", "bundle": str(run / "standardized_classification")}))


if __name__ == "__main__":
    main()
