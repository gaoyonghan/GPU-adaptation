"""Model-native output verification and task completion manifest."""
import sys
from pathlib import Path
TASK=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(TASK))
from evaluate import read,write,require,file_hash
def complete_manifest(output,origin,inference_executed):
    output=Path(output);p=read(output/"protocol.json")
    if p.get("task")=="coco_pose_gt_boxes":
        task="pose"
        rows=read(output/"predictions.json")
        require(p.get("state")=="completed","Incomplete pose inference")
        require(file_hash(output/"predictions.json")==p["predictions_sha256"],"Prediction hash mismatch")
        require(len(rows)==p["timing"]["timed_instances"]==len(p["selected_annotation_ids"]),"Pose coverage mismatch")
        count=len(rows);phase="full" if len(p["image_ids"])==5000 else "smoke"
    elif p.get("schema")=="hpatches-matching-v1":
        task="matching";c=read(output/"completion.json")
        require(c["predictions_sha256"]==file_hash(output/"predictions.jsonl"),"Prediction hash mismatch")
        require(c["manifest_sha256"]==file_hash(output/"manifest.json"),"Pair manifest hash mismatch")
        require(c["num_pairs"]==p["num_pairs"],"Pair coverage mismatch")
        count=c["num_pairs"];phase="smoke" if p["limit_pairs"] else "full"
    else:raise ValueError("Unsupported native protocol")
    value=dict(state="completed",task=task,bundles=["."],phase=phase,completed_items=count,
               origin=origin,inference_executed_in_this_command=inference_executed)
    write(output/"inference_output.json",value)
    return value
