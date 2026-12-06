"""Score the JoyTag project bundle without executing the model."""
import argparse
from pathlib import Path

from common import (ARCHIVE_HASH, COUNT, MODEL_ID, MODEL_REVISION, SCHEMA, TAG_COUNT,
                    THRESHOLD, file_hash, read_json, require, write_json)


def calculate_metrics(truth, scores, tags):
    import numpy as np
    import sklearn
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support

    predicted = scores > THRESHOLD
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, average=None, zero_division=0)
    eligible = np.flatnonzero(support > 0)
    require(len(eligible) > 0, "No observed positive tags")
    ap = average_precision_score(truth[:, eligible], scores[:, eligible], average=None)
    ap = np.atleast_1d(ap)
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        truth, predicted, average="micro", zero_division=0)
    per_tag = [{"id": i, "name": tags[i], "support": int(support[i]),
                "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
               for i in range(len(tags))]
    for i, value in zip(eligible, ap):
        per_tag[int(i)]["average_precision"] = float(value)
    return {"metrics": {"mAP": float(ap.mean()), "micro_precision": float(micro_p),
                        "micro_recall": float(micro_r), "micro_f1": float(micro_f1),
                        "macro_f1": float(f1[eligible].mean())},
            "evaluated_macro_tag_ids": eligible.tolist(), "per_tag": per_tag,
            "evaluator": {"library": "scikit-learn", "version": sklearn.__version__}}


def evaluate(run_dir, predictions_path=None):
    import numpy as np

    run = Path(run_dir).resolve(strict=True)
    protocol = read_json(run / "protocol.json")
    require(protocol["schema"] == SCHEMA and protocol["scoring_ready"] is True,
            "Inference bundle is incomplete")
    require(protocol["model_id"] == MODEL_ID and protocol["model_revision"] == MODEL_REVISION,
            "Model identity differs")
    require(protocol["dataset"]["archive_sha256"] == ARCHIVE_HASH, "Dataset identity differs")
    require(protocol["threshold"] == THRESHOLD and protocol["threshold_operator"] == ">",
            "Threshold differs")
    expected_files = {"samples.json", "labels.json", "predictions.npy"}
    require(set(protocol["artifact_sha256"]) == expected_files, "Artifact manifest differs")
    for name, expected in protocol["artifact_sha256"].items():
        path = predictions_path if name == "predictions.npy" and predictions_path else run / name
        require(not path.is_symlink() and file_hash(path) == expected, f"Artifact checksum differs: {name}")
    tags = read_json(run / "labels.json")
    samples = read_json(run / "samples.json")
    scores = np.load(predictions_path or run / "predictions.npy", mmap_mode="r", allow_pickle=False)
    require(len(samples) == len({row["sample_id"] for row in samples}) == COUNT,
            "Sample coverage differs")
    require(len(tags) == len(set(tags)) == TAG_COUNT, "Tag coverage differs")
    require(scores.shape == (COUNT, TAG_COUNT) and scores.dtype == np.float32,
            "Prediction shape or dtype differs")
    require(np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all(),
            "Invalid predicted probabilities")
    truth = np.zeros(scores.shape, dtype=bool)
    for index, sample in enumerate(samples):
        labels = sample["labels"]
        require(len(labels) == len(set(labels)) and
                all(type(tag) is int and 0 <= tag < TAG_COUNT for tag in labels), "Invalid ground truth")
        truth[index, labels] = True
    result = calculate_metrics(truth, scores, tags)
    result.update(state="completed", schema=SCHEMA, model_id=MODEL_ID,
                  scope={"images": COUNT, "model_tags": TAG_COUNT,
                         "macro_tags_with_positives": len(result["evaluated_macro_tag_ids"])},
                  protocol_sha256=file_hash(run / "protocol.json"),
                  input_sha256=protocol["artifact_sha256"], evaluation=protocol["evaluation"],
                  threshold=THRESHOLD, inference_executed=False)
    write_json(run / "metrics.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.run_dir)
    print(f"mAP={result['metrics']['mAP']:.6f}; Micro-F1={result['metrics']['micro_f1']:.6f}; "
          f"Macro-F1={result['metrics']['macro_f1']:.6f}")
