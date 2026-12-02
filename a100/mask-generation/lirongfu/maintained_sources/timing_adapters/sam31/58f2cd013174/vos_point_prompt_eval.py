#!/usr/bin/env python3
"""Complete SAM 3.1 VOS adapter using points derived from GT masks.

Preprocess packed PNG annotations into one positive point per object, propagate
with Meta's public predictor, then save indexed PNG masks and a JSON summary.
This is functional test code, not a strict reproduction of the unreleased
mask-initialized evaluator behind the numbers in RELEASE_SAM3p1.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def frame_key(path: Path):
    try:
        return (0, int(path.stem))
    except ValueError:
        return (1, path.stem)


def load_prompts(frame_paths, ann_dir: Path, include_later: bool, per_object_png: bool):
    """Return the first positive-mask centroid for every visible object."""
    prompts, palette = {}, None
    for frame_idx, frame_path in enumerate(frame_paths):
        if per_object_png:
            candidates = []
            for obj_dir in ann_dir.iterdir():
                if not obj_dir.is_dir() or not obj_dir.name.isdigit():
                    continue
                ann_path = obj_dir / f"{frame_path.stem}.png"
                if ann_path.exists():
                    candidates.append(
                        (int(obj_dir.name), np.asarray(Image.open(ann_path)) > 0)
                    )
        else:
            ann_path = ann_dir / f"{frame_path.stem}.png"
            if not ann_path.exists():
                continue
            image = Image.open(ann_path)
            palette = palette or image.getpalette()
            packed = np.asarray(image)
            candidates = [
                (int(obj_id), packed == obj_id)
                for obj_id in np.unique(packed)
                if obj_id > 0
            ]
        for obj_id, mask in candidates:
            if obj_id in prompts:
                continue
            yy, xx = np.nonzero(mask)
            if len(xx):
                prompts[obj_id] = (
                    frame_idx,
                    float(xx.mean() / mask.shape[1]),
                    float(yy.mean() / mask.shape[0]),
                )
        if prompts and not include_later:
            break
    return prompts, palette


def output_masks(outputs):
    ids = outputs.get("out_obj_ids", [])
    masks = outputs.get("out_binary_masks", [])
    return {
        int(obj_id): np.asarray(mask).squeeze().astype(bool)
        for obj_id, mask in zip(ids, masks)
    }


def save_indexed(path: Path, per_object, shape, palette):
    merged = np.zeros(shape, dtype=np.uint8)
    for obj_id in sorted(per_object, reverse=True):
        merged[np.asarray(per_object[obj_id]).reshape(shape)] = obj_id
    out = Image.fromarray(merged, mode="P")
    if palette:
        out.putpalette(palette)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)


def save_per_object(root: Path, frame_name: str, per_object, shape):
    for obj_id, mask in per_object.items():
        path = root / f"{obj_id:03d}" / f"{frame_name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(mask).reshape(shape).astype(np.uint8) * 255).save(
            path
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", required=True, help="root/video/*.jpg")
    parser.add_argument("--annotations", required=True, help="root/video/*.png")
    parser.add_argument("--output", required=True)
    parser.add_argument("--video-list")
    parser.add_argument("--track-later-objects", action="store_true")
    parser.add_argument("--per-object-png", action="store_true")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    args = parser.parse_args()

    # Delayed import leaves static inspection and --help lightweight.
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    frames_root, anns_root, output_root = map(
        Path, (args.frames, args.annotations, args.output)
    )
    if args.video_list:
        videos = [
            line.strip()
            for line in Path(args.video_list).read_text().splitlines()
            if line.strip()
        ]
    else:
        videos = sorted(path.name for path in frames_root.iterdir() if path.is_dir())

    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=args.checkpoint,
        use_fa3=False,
        compile=False,
        warm_up=False,
    )
    run_videos(predictor, args, videos)


def run_videos(predictor, args, videos):
    frames_root, anns_root, output_root = map(
        Path, (args.frames, args.annotations, args.output)
    )
    summary = {"protocol": "one-positive-centroid-point-per-object", "videos": {}}
    import _forward_native as _ftn

    for video in videos:
        _ftn.begin()
        frame_paths = sorted(
            [
                p
                for p in (frames_root / video).iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg"}
            ],
            key=frame_key,
        )
        if not frame_paths:
            continue
        prompts, palette = load_prompts(
            frame_paths,
            anns_root / video,
            include_later=args.track_later_objects,
            per_object_png=args.per_object_png,
        )
        if not prompts:
            summary["videos"][video] = {"status": "skipped-no-annotation"}
            continue

        session_id = predictor.handle_request(
            {"type": "start_session", "resource_path": str(frames_root / video)}
        )["session_id"]
        try:
            for obj_id, (frame_idx, x, y) in sorted(prompts.items()):
                predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": frame_idx,
                        "points": [[x, y]],
                        "point_labels": [1],
                        "obj_id": obj_id,
                        "rel_coordinates": True,
                    }
                )
            frame_outputs = {}
            for response in predictor.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "forward",
                    "start_frame_index": min(p[0] for p in prompts.values()),
                    "output_prob_thresh": args.score_threshold,
                }
            ):
                frame_outputs[int(response["frame_index"])] = output_masks(
                    response["outputs"]
                )

            with Image.open(frame_paths[0]) as first:
                shape = (first.height, first.width)
            for frame_idx, per_object in frame_outputs.items():
                if args.per_object_png:
                    save_per_object(
                        output_root / video,
                        frame_paths[frame_idx].stem,
                        per_object,
                        shape,
                    )
                else:
                    save_indexed(
                        output_root / video / f"{frame_paths[frame_idx].stem}.png",
                        per_object,
                        shape,
                        palette,
                    )
            summary["videos"][video] = {
                "status": "ok",
                "objects": sorted(prompts),
                "frames": len(frame_outputs),
            }
            _ftn.finish("video:" + video, len(frame_outputs))
        finally:
            predictor.handle_request(
                {"type": "close_session", "session_id": session_id}
            )

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
