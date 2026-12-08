"""Compare completed classification bundles before replacing existing results."""
from pathlib import Path
from evaluate import load_bundle, read, file_hash

def compare_results(previous, current):
    previous,current=Path(previous),Path(current)
    old_gt,old_pred,old_protocol=load_bundle(previous)
    new_gt,new_pred,new_protocol=load_bundle(current)
    old_metrics,new_metrics=read(previous/"metrics.json"),read(current/"metrics.json")
    lookup={row["sample_id"]:row for row in old_pred}
    same_ids=set(lookup)=={r["sample_id"] for r in new_pred}
    top1=[];topk=[];max_score_delta=0.0
    if same_ids:
        for row in new_pred:
            old=lookup[row["sample_id"]]
            if row["prediction"]!=old["prediction"]:top1.append(row["sample_id"])
            if row["topk"]!=old["topk"]:topk.append(row["sample_id"])
            if old.get("scores") is not None and row.get("scores") is not None:
                max_score_delta=max(max_score_delta,max(abs(a-b) for a,b in zip(old["scores"],row["scores"])))
    checks={"same_ground_truth":old_gt==new_gt,"same_sample_ids":same_ids,
            "same_model":old_protocol.get("model")==new_protocol.get("model"),
            "same_model_files":old_protocol.get("source",{}).get("model_files")==new_protocol.get("source",{}).get("model_files"),
            "same_ground_truth_files":old_protocol.get("source",{}).get("ground_truth")==new_protocol.get("source",{}).get("ground_truth"),
            "same_scope":old_metrics["scope"]==new_metrics["scope"],
            "same_metrics":old_metrics["metrics"]==new_metrics["metrics"],
            "same_per_class_metrics":old_metrics["per_class"]==new_metrics["per_class"],
            "same_top1_predictions":same_ids and not top1,
            "same_top5_rankings":same_ids and not topk}
    return {"matched":all(checks.values()),"checks":checks,"images":len(new_pred),
            "different_top1_count":len(top1) if same_ids else None,
            "different_top5_ranking_count":len(topk) if same_ids else None,
            "different_top1_examples":top1[:20],"different_top5_examples":topk[:20],
            "maximum_absolute_logit_difference":max_score_delta if same_ids else None,
            "previous_metrics":old_metrics["metrics"],"current_metrics":new_metrics["metrics"],
            "previous_forward_timing":read(previous/"forward_timing.json"),
            "current_forward_timing":read(current/"forward_timing.json"),
            "previous_prediction_sha256":file_hash(previous/"predictions.json"),
            "current_prediction_sha256":file_hash(current/"predictions.json"),
            "note":"Timing and logits are recorded separately; equality requires identical classification metrics and per-image Top1 and Top5 rankings."}
