#!/usr/bin/env python3
"""Unified CPU evaluation: COCO human pose and HPatches feature matching.
Does not load models. Dataset adapters and inference stay inside each model.
"""
import argparse
import sys
sys.dont_write_bytecode = True
import importlib.metadata
import math
"""Shared COCO pose evaluation utilities."""
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def selected_instances(annotation, image_ids):
    selected = set(image_ids)
    return sorted((a for a in annotation["annotations"]
                   if a["image_id"] in selected and a["category_id"] == 1
                   and not a.get("iscrowd", 0) and a["num_keypoints"] > 0),
                  key=lambda a: (a["image_id"], a["id"]))

def evaluate_pose(bundle, dataset):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    bundle = Path(bundle)
    protocol = read(bundle / "protocol.json")
    require(protocol["state"] == "completed" and protocol["task"] == "coco_pose_gt_boxes",
            "Inference is incomplete or protocol task differs")
    annotation_path = Path(dataset) / "annotations/person_keypoints_val2017.json"
    require(file_hash(annotation_path) == protocol["annotation"]["sha256"], "Annotation hash mismatch")
    require(file_hash(bundle / "predictions.json") == protocol["predictions_sha256"],
            "Prediction hash mismatch")
    annotation = read(annotation_path)
    require(set(protocol["image_ids"]) <= {i["id"] for i in annotation["images"]}, "Unknown image IDs")
    joint_indices = protocol.get("joint_indices", list(range(17)))
    require(joint_indices in (list(range(17)), list(range(13))), "Unsupported joint subset")
    require(len(set(protocol["image_ids"])) == len(protocol["image_ids"]), "Duplicate image selection")
    expected = selected_instances(annotation, protocol["image_ids"])
    require(protocol["selected_annotation_ids"] == [a["id"] for a in expected], "Selected GT instance IDs mismatch")
    predictions = read(bundle / "predictions.json")
    lookup = {a["id"]: a for a in expected}
    ids = [p["annotation_id"] for p in predictions]
    require(len(ids) == len(set(ids)) == len(expected) and set(ids) == set(lookup),
            "Prediction and GT instance coverage differ")
    for prediction in predictions:
        target = lookup[prediction["annotation_id"]]
        require(prediction["image_id"] == target["image_id"] and prediction["category_id"] == 1,
                "Image/category mismatch")
        keypoints = prediction["keypoints"]
        require(len(keypoints) == len(joint_indices) * 3 and all(math.isfinite(v) for v in keypoints),
                "Expected finite keypoints in the declared joint subset")
        require(math.isfinite(prediction["score"]), "Invalid instance score")
    require(protocol["timing"]["timed_instances"] == len(expected), "Timing coverage differs")
    ground_truth = COCO(str(annotation_path))
    if len(joint_indices) != 17:
        for category in ground_truth.dataset["categories"]:
            if category["id"] == 1:
                category["keypoints"] = [category["keypoints"][i] for i in joint_indices]
                category["skeleton"] = []
        for target in ground_truth.dataset["annotations"]:
            points = target["keypoints"]
            target["keypoints"] = [v for i in joint_indices for v in points[3*i:3*i+3]]
            target["num_keypoints"] = sum(v > 0 for v in target["keypoints"][2::3])
        ground_truth.createIndex()
    detections = ground_truth.loadRes(predictions)
    evaluator = COCOeval(ground_truth, detections, "keypoints")
    evaluator.params.imgIds = protocol["image_ids"]
    evaluator.params.catIds = [1]
    evaluator.params.kpt_oks_sigmas = evaluator.params.kpt_oks_sigmas[joint_indices]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = ["AP", "AP50", "AP75", "AP_medium", "AP_large",
             "AR", "AR50", "AR75", "AR_medium", "AR_large"]
    metrics = {name: float(value) if value >= 0 else None for name, value in zip(names, evaluator.stats)}
    hits, count = 0, 0
    original_lookup = {a["id"]: a for a in annotation["annotations"]}
    for prediction in predictions:
        target = original_lookup[prediction["annotation_id"]]
        scale = max(target["bbox"][2:])
        for destination, source in enumerate(joint_indices):
            tx, ty, visibility = target["keypoints"][source*3:source*3+3]
            if visibility > 0:
                px, py, _ = prediction["keypoints"][destination*3:destination*3+3]
                hits += math.hypot(px-tx, py-ty) <= 0.2*scale
                count += 1
    metrics["PCK_bboxmax_0.2"] = hits/count if count else None
    result = dict(task="coco_pose_gt_boxes", benchmark=protocol.get("benchmark", "COCO17_GT_boxes"), model=protocol["model"], metric_unit="fraction",
                  metrics=metrics, timing=protocol["timing"],
                  scope=dict(images=len(protocol["image_ids"]), instances=len(expected)),
                  protocol_sha256=file_hash(bundle / "protocol.json"),
                  evaluator=dict(name="pycocotools.COCOeval", version=importlib.metadata.version("pycocotools")),
                  qualification=("COCO upper-body13; GT-person crop plus detector alignment ROI; no flip test" if len(joint_indices)==13 else "COCO17; GT boxes; single-scale; no flip test; no pose NMS"),
                  limitations=["Uses GT person crops; full-scene detector quality is unmeasured."] + (["Only COCO upper-body13 joints are supported; AP is not directly comparable with COCO17."] if len(joint_indices)==13 else []))
    write(bundle / "metrics.json", result)
    return result

EXCLUDED = ["i_contruction", "i_crownnight", "i_dc", "i_pencils",
            "i_whitebuilding", "v_artisans", "v_astronautis", "v_talent"]
MATCH_SCHEMA = "hpatches-matching-v1"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()

def matching_manifest(root, all_sequences=False, limit=0):
    import numpy as np
    from PIL import Image
    root = Path(root)
    folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(("i_", "v_")))
    if not all_sequences:
        folders = [p for p in folders if p.name not in EXCLUDED]
    if not folders:
        raise ValueError(f"No HPatches sequences under {root}")
    pairs = []
    image_cache = {}
    for folder in folders:
        for j in range(2,7):
            imgs = []
            for k in (1,j):
                rel = str((folder / f"{k}.ppm").relative_to(root))
                if rel not in image_cache:
                    with Image.open(root/rel) as im:
                        wh = list(im.size)
                    image_cache[rel] = {"path":rel, "size":wh, "sha256":sha256(root/rel)}
                imgs.append(image_cache[rel])
            hfile = folder / f"H_1_{j}"
            H = np.loadtxt(hfile).reshape(3,3)
            if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
                raise ValueError(f"Invalid homography: {hfile}")
            pairs.append({"pair_id":f"{folder.name}/1-{j}", "sequence":folder.name,
                          "group":"illumination" if folder.name.startswith("i_") else "viewpoint",
                          "image0":imgs[0], "image1":imgs[1], "H_0to1":H.tolist(),
                          "homography_sha256":sha256(hfile)})
            if limit and len(pairs) == limit:
                return pairs
    expected = 580 if all_sequences else 540
    if len(pairs) != expected:
        raise ValueError(f"Expected {expected} pairs, found {len(pairs)}; incomplete/different HPatches dataset")
    return pairs

THRESHOLDS = (1,3,5)
RANSAC = {"method":"cv2.RANSAC", "reprojection_threshold_px":3.0,
          "max_iterations":10000, "confidence":0.999, "seed":2026}

def project(points, H):
    p = np.column_stack((points, np.ones(len(points)))) @ H.T
    valid = np.isfinite(p).all(axis=1) & (np.abs(p[:,2]) > 1e-12)
    out = np.full((len(points),2), np.inf)
    out[valid] = p[valid,:2]/p[valid,2,None]
    return out

def auc(errors, threshold):
    errors = np.sort(np.asarray(errors, dtype=float))
    recall = np.arange(1,len(errors)+1,dtype=float)/len(errors)
    errors = np.r_[0., errors]
    recall = np.r_[0., recall]
    idx = np.searchsorted(errors, threshold, side="right")
    x = np.r_[errors[:idx], threshold]
    y = np.r_[recall[:idx], recall[idx-1]]
    return float(np.sum(np.diff(x)*(y[:-1]+y[1:])/2)/threshold)

def validate_prediction(pred, pair):
    if pred.get("pair_id") != pair["pair_id"]:
        raise ValueError("Prediction pair order/ID mismatch")
    pts = []
    for name in ("keypoints0","keypoints1"):
        p = np.asarray(pred[name], dtype=np.float64)
        if p.size == 0:
            p = p.reshape(0,2)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError(f"Invalid {name}: {pair['pair_id']}")
        pts.append(p)
    raw = np.asarray(pred["matches"])
    if raw.size == 0:
        raw = raw.reshape(0,2)
    if raw.ndim != 2 or raw.shape[1] != 2 or (raw.size and (not np.issubdtype(raw.dtype,np.integer))):
        raise ValueError("Matches must be integer Nx2 indices")
    raw = raw.astype(np.int64)
    for i in (0,1):
        if len(raw) and ((raw[:,i]<0).any() or (raw[:,i]>=len(pts[i])).any() or len(np.unique(raw[:,i])) != len(raw)):
            raise ValueError("Out-of-range or non-bijective matches")
    scores = np.asarray(pred["scores"],dtype=float)
    if scores.shape != (len(raw),) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():
        raise ValueError("Invalid match confidence scores")
    return pts[0],pts[1],raw

def score_pair(pred, pair):
    k0,k1,matches = validate_prediction(pred,pair)
    p0 = k0[matches[:,0]]
    p1 = k1[matches[:,1]]
    H = np.array(pair["H_0to1"])
    # Forward transfer error in the ORIGINAL second image pixels.
    distance = np.linalg.norm(project(p0,H)-p1,axis=1)
    correct = {str(t):int(np.count_nonzero(distance<=t)) for t in THRESHOLDS}
    error = float("inf")
    inliers = 0
    status = "insufficient_matches"
    if len(matches) >= 4:
        cv2.setRNGSeed(RANSAC["seed"])
        estimated, inlier = cv2.findHomography(p0,p1,cv2.RANSAC,
            RANSAC["reprojection_threshold_px"], maxIters=RANSAC["max_iterations"],
            confidence=RANSAC["confidence"])
        if estimated is not None and np.isfinite(estimated).all() and abs(np.linalg.det(estimated))>1e-12:
            w,h = pair["image0"]["size"]
            corners = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],dtype=float)
            error = float(np.linalg.norm(project(corners,estimated)-project(corners,H),axis=1).mean())
            status = "ok" if np.isfinite(error) else "invalid_projection"
            inliers = int(inlier.sum()) if inlier is not None else 0
        else:
            status = "homography_failed"
    return {"pair_id":pair["pair_id"], "group":pair["group"], "num_keypoints0":len(k0),
            "num_keypoints1":len(k1), "num_matches":len(matches), "correct_matches":correct,
            "precision":{str(t):correct[str(t)]/len(matches) if len(matches) else 0.0 for t in THRESHOLDS},
            "homography_corner_error_px":error if np.isfinite(error) else None,
            "ransac_inliers":inliers, "status":status}

def aggregate(rows):
    if not rows:
        raise ValueError("No pairs to aggregate")
    errors = [r["homography_corner_error_px"] if r["homography_corner_error_px"] is not None else float("inf") for r in rows]
    total = sum(r["num_matches"] for r in rows)
    return {"num_pairs":len(rows), "zero_match_pairs":sum(r["num_matches"]==0 for r in rows),
            "homography_estimation_failures":sum(r["status"]!="ok" for r in rows),
            "mean_matches_per_pair":total/len(rows),
            "matching_precision_macro":{str(t):float(np.mean([r["precision"][str(t)] for r in rows])) for t in THRESHOLDS},
            "matching_precision_micro":{str(t):sum(r["correct_matches"][str(t)] for r in rows)/total if total else 0.0 for t in THRESHOLDS},
            "homography_success_rate":{str(t):float(np.mean(np.asarray(errors)<=t)) for t in THRESHOLDS},
            "homography_auc":{str(t):auc(errors,t) for t in THRESHOLDS}}

def evaluate_matching(run, dataset):
    global np, cv2
    import numpy as np
    import cv2
    from PIL import Image
    run = Path(run)
    bundle = json.loads((run/"manifest.json").read_text())
    protocol = json.loads((run/"protocol.json").read_text())
    if bundle["schema"] != MATCH_SCHEMA or bundle["protocol_sha256"] != canonical_hash(protocol):
        raise ValueError("Schema/protocol mismatch")
    expected = matching_manifest(dataset,protocol["all_sequences"],protocol["limit_pairs"])
    if expected != bundle["pairs"]:
        raise ValueError("Dataset content/coverage differs from inference manifest")
    prediction_path = run/"predictions.jsonl"
    completion = json.loads((run/"completion.json").read_text())
    if completion["predictions_sha256"] != sha256(prediction_path) or completion["manifest_sha256"] != sha256(run/"manifest.json"):
        raise ValueError("Predictions/manifest changed since inference completion")
    predictions = [json.loads(line) for line in prediction_path.read_text().splitlines() if line.strip()]
    if len(predictions) != len(expected) or completion["num_pairs"] != len(expected):
        raise ValueError("Missing/extra predictions; refusing to score partial inference")
    cv2.setNumThreads(1)
    rows = [score_pair(p,e) for p,e in zip(predictions,expected)]
    metrics = {"schema":MATCH_SCHEMA, "scope":"smoke" if protocol["limit_pairs"] else "full",
        "dataset":"HPatches", "protocol_sha256":canonical_hash(protocol),
        "metric_units":"fractions in [0,1]; multiply by 100 for percent",
        "matching_error":"forward GT homography transfer error in original image1 pixels",
        "homography_error":"mean estimated-vs-GT projected four image0 corner distance in original image1 pixels",
        "ransac":RANSAC, "opencv_version":cv2.__version__, "overall":aggregate(rows),
        "groups":{g:aggregate([r for r in rows if r["group"]==g]) for g in ("illumination","viewpoint") if any(r["group"]==g for r in rows)},
        "timing":completion["timing"], "protocol":protocol}
    save_json(run/"pair_metrics.json",rows)
    save_json(run/"metrics.json",metrics)
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir",type=Path)
    group.add_argument("--bundle",type=Path)
    p.add_argument("--task",choices=["auto","pose","matching"],default="auto")
    p.add_argument("--dataset",type=Path)
    a=p.parse_args()
    run=(a.run_dir or a.bundle).resolve()
    manifest_path=run/"inference_output.json"
    if a.run_dir:
        require(manifest_path.is_file(),"Missing inference_output.json; use --bundle for native legacy outputs")
    output=read(manifest_path) if manifest_path.exists() else None
    if output:
        require(output.get("state")=="completed","Incomplete inference manifest")
        require(output.get("bundles")==["."],"Expected one model-native bundle")
    protocol=read(run/"protocol.json")
    task="matching" if protocol.get("schema")=="hpatches-matching-v1" else "pose" if protocol.get("task")=="coco_pose_gt_boxes" else None
    require(task is not None,"Unsupported evaluation protocol")
    require(a.task=="auto" or a.task==task,"Requested task differs from native protocol")
    if output:
        require(output.get("task")==task,"Manifest/native task mismatch")
    shared=Path(__file__).resolve().parent.parent/"Datasets"
    dataset=(a.dataset or shared/("COCO2017" if task=="pose" else "hpatches-sequences-release")).resolve()
    result=evaluate_pose(run,dataset) if task=="pose" else evaluate_matching(run,dataset)
    write(run/"evaluation_summary.json",dict(state="completed",task=task,results=[dict(bundle=str(run),metrics=result.get("metrics",result.get("overall")),scope=result.get("scope"))],evaluator_sha256=file_hash(Path(__file__))))
    print(json.dumps(dict(state="completed",task=task,result=str(run/"metrics.json")),ensure_ascii=False))
if __name__=="__main__":
    main()
