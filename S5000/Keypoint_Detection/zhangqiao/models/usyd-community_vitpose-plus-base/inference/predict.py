import sys
sys.dont_write_bytecode = True
#!/usr/bin/env python3
"""accelerator ViTPose inference with GT person boxes and a shared COCO scorer."""
import argparse
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from device_runtime import select_device, synchronize as device_synchronize, device_name, execution_info
import transformers
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor

from common import file_hash, read, require, selected_instances, write



JOINTS = ["Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear", "L_Shoulder", "R_Shoulder",
          "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hip", "R_Hip",
          "L_Knee", "R_Knee", "L_Ankle", "R_Ankle"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("/coco"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-images", type=int, default=0, help="0 selects all COCO validation images")
    parser.add_argument("--device",default="auto")
    args = parser.parse_args()
    require(args.batch_size > 0 and args.max_images >= 0, "Invalid batch size or image limit")

    args.output.mkdir(parents=True, exist_ok=False)
    config = read(args.model_dir / "config.json")
    require([config["id2label"][str(i)] for i in range(17)] == JOINTS, "Unexpected model joint order")
    annotation_path = args.dataset / "annotations/person_keypoints_val2017.json"
    annotation = read(annotation_path)
    category = next(c for c in annotation["categories"] if c["id"] == 1)
    require(category["keypoints"] == ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
            "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee",
            "left_ankle", "right_ankle"], "Unexpected annotation joint order")
    image_lookup = {image["id"]: image for image in annotation["images"]}
    require(len(image_lookup) == 5000, "Expected COCO val2017")
    image_ids = sorted(image_lookup)
    if args.max_images:
        eligible = {a["image_id"] for a in selected_instances(annotation, image_ids)}
        image_ids = [i for i in image_ids if i in eligible][:args.max_images]
    instances = selected_instances(annotation, image_ids)
    require(instances, "Empty evaluation selection")
    if not args.max_images:
        require(len(instances) == 6352, "Unexpected full evaluation scope")
    for image_id in image_ids:
        require((args.dataset / "val2017" / image_lookup[image_id]["file_name"]).is_file(),
                f"Missing COCO image {image_id}")
    for instance in instances:
        require(instance["bbox"][2] > 0 and instance["bbox"][3] > 0, "Invalid GT box")

    device = select_device(args.device)
    model, loading = VitPoseForPoseEstimation.from_pretrained(
        args.model_dir, local_files_only=True, output_loading_info=True)
    require(not any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
            f"Checkpoint mismatch: {loading}")
    model = model.eval().to(device)
    processor = VitPoseImageProcessor.from_pretrained(args.model_dir, local_files_only=True)
    num_experts = getattr(model.config.backbone_config, "num_experts", 1)
    expert_index = 0 if num_experts > 1 else None
    model_files = {name: file_hash(args.model_dir / name) for name in
                   ("model.safetensors", "config.json", "preprocessor_config.json")}
    protocol = dict(task="coco_pose_gt_boxes", state="running",
                    model=dict(id='usyd-community_vitpose-plus-base', expert_index=expert_index, weights=model_files),
                    annotation=dict(path=str(annotation_path), sha256=file_hash(annotation_path)),
                    image_ids=image_ids, selected_annotation_ids=[a["id"] for a in instances],
                    joint_order=category["keypoints"], input_size=processor.size,
                    instance_score="mean of all 17 native heatmap peak scores; GT box score=1",
                    protocol=dict(boxes="GT noncrowd persons with num_keypoints>0",
                                  flip_test=False, pose_nms=False, multi_scale=False),
                    execution=dict(device=device_name(device), dtype="float32",
                                   torch=torch.__version__, **execution_info(device),
                                   transformers=transformers.__version__),
                    runner_sha256=file_hash(Path(__file__)))
    write(args.output / "protocol.json", protocol)
    predictions = []
    forward_seconds = 0.0
    batch_count = 0
    with torch.inference_mode():
        for start in range(0, len(instances), args.batch_size):
            batch = instances[start:start + args.batch_size]
            images = []
            boxes = []
            for instance in batch:
                path = args.dataset / "val2017" / image_lookup[instance["image_id"]]["file_name"]
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
                boxes.append([instance["bbox"]])
            inputs = processor(images=images, boxes=boxes, return_tensors="pt").to(device)
            if expert_index is not None:
                inputs["dataset_index"] = torch.full((len(batch),), expert_index, dtype=torch.long, device=device)
            device_synchronize(device)
            started = perf_counter()
            outputs = model(**inputs)
            device_synchronize(device)
            forward_seconds += perf_counter() - started
            batch_count += 1
            require(outputs.heatmaps.device.type == device.type and outputs.heatmaps.shape[:2] == (len(batch), 17),
                    "Unexpected heatmaps device or shape")
            poses = processor.post_process_pose_estimation(outputs, boxes=boxes, threshold=None)
            for instance, image_poses in zip(batch, poses):
                require(len(image_poses) == 1, "Expected one result per GT box")
                pose = image_poses[0]
                require(pose["labels"].tolist() == list(range(17)), "Missing joint output")
                keypoints = torch.cat((pose["keypoints"], pose["scores"][:, None]), dim=1)
                predictions.append(dict(annotation_id=instance["id"], image_id=instance["image_id"],
                                        category_id=1, keypoints=keypoints.flatten().tolist(),
                                        score=float(pose["scores"].mean())))
            if start == 0 or len(predictions) == len(instances) or batch_count % 50 == 0:
                print(f"{'usyd-community_vitpose-plus-base'}: {len(predictions)}/{len(instances)} persons", flush=True)
    require(len(predictions) == len(instances), "Incomplete prediction coverage")
    require(file_hash(annotation_path) == protocol["annotation"]["sha256"], "Annotations changed during run")
    write(args.output / "predictions.json", predictions)
    timing = dict(scope="pose network forward including first batch and device synchronization",
                  forward_seconds=forward_seconds, timed_instances=len(predictions),
                  mean_forward_ms_per_person=forward_seconds / len(predictions) * 1000,
                  batch_size=args.batch_size, batches=batch_count,
                  source_images=len(image_ids), device=device_name(device), dtype="float32")
    write(args.output / "forward_timing.json", timing)
    protocol.update(state="completed", predictions_sha256=file_hash(args.output / "predictions.json"), timing=timing)
    write(args.output / "protocol.json", protocol)
    print(timing,flush=True)


if __name__ == "__main__":
    main()
