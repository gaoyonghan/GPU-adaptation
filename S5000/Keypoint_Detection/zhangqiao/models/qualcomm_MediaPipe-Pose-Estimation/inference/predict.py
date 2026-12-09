import sys
sys.dont_write_bytecode = True
#!/usr/bin/env python3
"""accelerator Qualcomm-source pose inference with GT person boxes."""
import argparse
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from device_runtime import select_device, synchronize as device_synchronize, device_name, execution_info
from qualcomm_adapters import load_lite, load_media, crop_image, decode_lite, decode_media, rotated_media_rois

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
    family = "mediapipe"
    joint_indices = list(range(17 if family == "litehrnet" else 13))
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
    detector_verified = False
    if family == "litehrnet":
        model = load_lite(args.model_dir)
        names = ["litehrnet_18_coco_256x192.pth", "litehrnet_18_coco_256x192.py",
                 "Lite-HRNet-hrnet/models/backbones/litehrnet.py"]
    else:
        model, detector = load_media(args.model_dir)
        detector = detector.to(device).eval()
        with torch.inference_mode():
            detector_outputs = detector(torch.zeros(1, 3, 128, 128, device=device))
            require(all(t.device.type == device.type for t in detector_outputs), "Detector did not execute on accelerator")
        print("Detector accelerator forward verified", [list(t.shape) for t in detector_outputs], flush=True)
        detector_verified = True
        detector.load_anchors(str(Path(__file__).parent / "MediaPipePyTorch-master/anchors_pose.npy"))
        del detector_outputs
        names = ["blazepose_landmark.pth", "blazepose.pth",
                 "MediaPipePyTorch-master/blazepose_landmark.py",
                 "MediaPipePyTorch-master/blazebase.py"]
    model = model.eval().to(device)
    model_files = {name: file_hash(args.model_dir / name if (args.model_dir / name).exists() else Path(__file__).parent / name) for name in names}
    input_size = dict(height=256, width=192 if family == "litehrnet" else 256)
    protocol = dict(task="coco_pose_gt_boxes", state="running",
                    model=dict(id='qualcomm_MediaPipe-Pose-Estimation', weights=model_files, family=family),
                    annotation=dict(path=str(annotation_path), sha256=file_hash(annotation_path)),
                    image_ids=image_ids, selected_annotation_ids=[a["id"] for a in instances],
                    joint_order=[category["keypoints"][i] for i in joint_indices],
                    joint_indices=joint_indices,
                    benchmark="COCO17_GT_boxes" if family == "litehrnet" else "COCO_upper_body13_GT_boxes",
                    input_size=input_size,
                    instance_score="mean of native joint peaks" if family == "litehrnet" else "native pose flag repeated as exchange joint scores",
                    detector_forward_verified=detector_verified,
                    protocol=dict(boxes="GT noncrowd persons with num_keypoints>0",
                                  flip_test=False, pose_nms=False, multi_scale=False),
                    execution=dict(device=device_name(device), dtype="float32",
                                   torch=torch.__version__, **execution_info(device),
                                   variant="uploaded_pytorch_source"),
                    runner_sha256=file_hash(Path(__file__)))
    write(args.output / "protocol.json", protocol)
    predictions = []
    forward_seconds = 0.0
    detector_seconds = 0.0
    roi_fallbacks = 0
    batch_count = 0
    with torch.inference_mode():
        for start in range(0, len(instances), args.batch_size):
            batch = instances[start:start + args.batch_size]
            crops = []
            transforms = []
            for instance in batch:
                path = args.dataset / "val2017" / image_lookup[instance["image_id"]]["file_name"]
                with Image.open(path) as image:
                    crop, transform = crop_image(image.convert("RGB"), instance["bbox"], family)
                crops.append(crop)
                transforms.append(transform)
            if family == "mediapipe":
                detector_pixels = torch.nn.functional.interpolate(
                    torch.stack(crops), size=(128,128), mode="bilinear", align_corners=False).to(device)
                device_synchronize(device)
                detect_started = perf_counter()
                raw_outputs = detector(detector_pixels)
                device_synchronize(device)
                detector_seconds += perf_counter() - detect_started
                roi_pixels, transforms, fallbacks = rotated_media_rois(
                    detector, model.landmark, raw_outputs, crops, transforms)
                roi_fallbacks += fallbacks
                pixels = roi_pixels.to(device)
            else:
                pixels = torch.stack(crops).to(device)
            device_synchronize(device)
            started = perf_counter()
            outputs = model(pixels)
            device_synchronize(device)
            forward_seconds += perf_counter() - started
            batch_count += 1
            if family == "litehrnet":
                require(outputs.device.type == device.type and outputs.shape[:2] == (len(batch), 17),
                        "Unexpected LiteHRNet output")
                points, scores, instance_scores = decode_lite(outputs, transforms)
            else:
                require(outputs[1].device.type == device.type and outputs[1].shape == (len(batch), 25, 4),
                        "Unexpected MediaPipe output")
                points, scores, instance_scores = decode_media(outputs, transforms)
            for index, instance in enumerate(batch):
                keypoints = [[float(x), float(y), float(confidence)]
                             for (x, y), confidence in zip(points[index], scores[index])]
                predictions.append(dict(annotation_id=instance["id"], image_id=instance["image_id"],
                                        category_id=1, keypoints=[v for point in keypoints for v in point],
                                        score=float(instance_scores[index])))
            if start == 0 or len(predictions) == len(instances) or batch_count % 50 == 0:
                print(f"{'qualcomm_MediaPipe-Pose-Estimation'}: {len(predictions)}/{len(instances)} persons", flush=True)
    require(len(predictions) == len(instances), "Incomplete prediction coverage")
    require(file_hash(annotation_path) == protocol["annotation"]["sha256"], "Annotations changed during run")
    write(args.output / "predictions.json", predictions)
    protocol["roi"] = dict(
        method="detector alignment ROI inside GT-person crop" if family == "mediapipe" else "GT affine crop",
        detector_threshold=0.75 if family == "mediapipe" else None,
        fallback_to_gt_crop_count=roi_fallbacks)
    timing = dict(scope="pose network forward including first batch and device synchronization",
                  forward_seconds=forward_seconds, timed_instances=len(predictions),
                  mean_forward_ms_per_person=forward_seconds / len(predictions) * 1000,
                  batch_size=args.batch_size, batches=batch_count,
                  source_images=len(image_ids), device=device_name(device), dtype="float32")
    if family == "mediapipe":
        timing["landmark_forward_seconds"] = forward_seconds
        timing["detector_forward_seconds"] = detector_seconds
        timing["forward_seconds"] = forward_seconds + detector_seconds
        timing["mean_forward_ms_per_person"] = (forward_seconds + detector_seconds) / len(predictions) * 1000
        timing["scope"] = "detector plus landmark accelerator forward; CPU ROI and decoding excluded"
    write(args.output / "forward_timing.json", timing)
    protocol.update(state="completed", predictions_sha256=file_hash(args.output / "predictions.json"), timing=timing)
    write(args.output / "protocol.json", protocol)
    print(timing,flush=True)


if __name__ == "__main__":
    main()
