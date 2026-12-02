"""Compare classification identities, labels, native rankings and metrics."""
import json
from pathlib import Path

def compare_results(previous, current):
    previous,current=Path(previous),Path(current)
    def read(p): return json.loads(p.read_text())
    old={r["sample_id"]:r for r in read(previous/"predictions.json")}
    new={r["sample_id"]:r for r in read(current/"predictions.json")}
    ids_equal=old.keys()==new.keys()
    common=old.keys() & new.keys()
    top1=sum(old[s]["prediction"]!=new[s]["prediction"] for s in common)
    top5=sum(old[s]["topk"]!=new[s]["topk"] for s in common)
    scores_equal=all(old[s].get("scores")==new[s].get("scores") for s in common)
    delta=max((abs(a-b) for s in common for a,b in zip(old[s].get("scores") or [],new[s].get("scores") or [])),default=0.0)
    annotations_equal=read(previous/"annotations.json")==read(current/"annotations.json")
    om=read(previous/"metrics.json")["metrics"]
    nm=read(current/"metrics.json")["metrics"]
    metrics_equal=om==nm
    return dict(matched=ids_equal and annotations_equal and top1==0 and top5==0 and metrics_equal,
                previous=str(previous),current=str(current),images=len(new),
                sample_ids_equal=ids_equal,annotations_equal=annotations_equal,
                top1_mismatches=top1,top5_order_mismatches=top5,
                metrics_equal=metrics_equal,scores_exactly_equal=scores_equal,
                max_logit_abs_difference=delta,
                timing_comparison="Performance recorded separately; not part of accuracy match.",
                previous_forward_timing=read(previous/"forward_timing.json") if (previous/"forward_timing.json").exists() else None,
                current_forward_timing=read(current/"forward_timing.json") if (current/"forward_timing.json").exists() else None)
