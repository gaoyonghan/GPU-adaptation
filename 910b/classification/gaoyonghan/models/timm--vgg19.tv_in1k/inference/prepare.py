#!/usr/bin/env python3
"""Convert native predictions into a model-eval/score-classification/v1 bundle."""
import argparse
import hashlib
import json
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1]
CONFIG = json.loads((MODEL / "inference/entrypoint.json").read_text())
SCHEMA = "model-eval/score-classification/v1"
POLICY = {
    "task": "single_label_classification", "top_k": [1, 5],
    "top5_when_classes_below_five": "not_applicable",
    "top5_when_ranking_missing": "unavailable",
    "ranking": "preserve_native_order_no_new_tie_break",
    "macro_labels": "observed_ground_truth_classes", "zero_division": 0,
    "unit": "fraction", "sample_weight": "uniform",
}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def categories_for(data_root, cfg):
    import timm
    if cfg["layout"] == "holdout":
        index = json.loads((Path(data_root) / "index.json").read_text())
        classes = index["classes"]
        if cfg.get("label_space"):
            info = Path(timm.data.__file__).parent / "_info"
            src = (info / cfg["label_space"]["from_synsets"]).read_text().split()
            dst = (info / cfg["label_space"]["to_synsets"]).read_text().split()
            if src != list(classes):
                raise SystemExit("class order mismatch")
            pos = {w: i for i, w in enumerate(dst)}
            mapping = [pos[w] for w in src]
            return [dict(id=i, name=n) for i, n in enumerate(dst)], mapping
        return [dict(id=i, name=n) for i, n in enumerate(classes)], None
    return [dict(id=i, name=f"class_{i}") for i in range(cfg["num_classes"])], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--phase", choices=("full", "smoke"), default="full")
    args = ap.parse_args()
    run = args.run_dir.resolve()
    status = json.loads((run / "status.json").read_text())
    if status.get("state") != "completed":
        raise SystemExit("native run incomplete")
    categories, mapping = categories_for(MODEL.parents[3] / CONFIG["dataset_root"], CONFIG)
    remap = (lambda x: mapping[x]) if mapping else (lambda x: x)

    rows = [json.loads(line) for line in (run / "predictions.jsonl").open(encoding="utf-8")]
    samples = [dict(sample_id=r["sample_id"], label=remap(r["target"])) for r in rows]
    predictions = [dict(sample_id=r["sample_id"], prediction=r["prediction"], topk=r["topk"],
                        scores=r["topk_scores"]) for r in rows]
    out = run / "standardized_classification"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "annotations.json", dict(schema="model-eval/classification-annotations/v1",
                                         categories=categories, samples=samples))
    write(out / "predictions.json", predictions)
    write(out / "protocol.json", dict(
        schema=SCHEMA, scoring_ready=True, evaluation=POLICY,
        model=dict(sequence=CONFIG.get("sequence"), model_id=CONFIG["model_id"]),
        dataset={**CONFIG["dataset"], "scope": "smoke" if args.phase == "smoke" else CONFIG["dataset"]["scope"]}, qualification=CONFIG.get("qualification"),
        limitations=CONFIG.get("limitations", []),
        conversion=dict(adapter="native_labels", ranking="native_saved_order",
                        label_space=CONFIG.get("label_space")),
        completed_sample_ids=sorted(r["sample_id"] for r in samples),
        prediction_count=len(predictions),
        artifact_sha256={n: file_hash(out / n) for n in ("annotations.json", "predictions.json")}))
    manifest = dict(task="classification", phase=args.phase, state="completed",
                    bundles=[str(out.relative_to(run))], protocol=SCHEMA)
    (run / "inference_output.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({"state": "completed", "bundle": str(out), "classes": len(categories)}))


if __name__ == "__main__":
    main()
