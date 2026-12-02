from __future__ import annotations


def run_video(runtime, args, metric):
    MODEL_SPEC = runtime.context.spec
    name = MODEL_SPEC["dataset"]
    data = runtime.data[name]
    if name == "DAVIS-2017":
        root = data / "DAVIS"
        (frames, annotations) = (root / "JPEGImages/480p", root / "Annotations/480p")
        videos = (root / "ImageSets/2017/val.txt").read_text().split()
    elif name == "SeCVOS":
        (frames, annotations) = (data / "JPEGImages", data / "Annotations")
        videos = (data / "video_id.txt").read_text().split()
    else:
        root = data / "data/valid"
        (frames, annotations) = (root / "JPEGImages", root / "Annotations")
        videos = sorted((p.name for p in frames.iterdir() if p.is_dir()))
    videos = videos[: args.max_samples or None]
    per_object = MODEL_SPEC["backend"] == "sec"
    pending = []
    for video in videos:
        expected = (
            list((annotations / video).glob("*/*.png"))
            if per_object
            else list((frames / video).glob("*.jpg"))
        )
        required = (
            [
                runtime.result / video / p.relative_to(annotations / video)
                for p in expected
            ]
            if per_object
            else [runtime.result / video / (p.stem + ".png") for p in expected]
        )
        if not required or any((not path.is_file() for path in required)):
            pending.append(video)
    runtime.expected_timing_count = sum(
        (
            sum(
                (
                    p.suffix.lower() in {".jpg", ".jpeg"}
                    for p in (frames / video).iterdir()
                )
            )
            for video in videos
        )
    )
    if any(
        (
            "video:" + video not in runtime.forward_journal.units
            for video in videos
            if video not in pending
        )
    ):
        runtime.timing_complete = False
    if pending:
        from contextlib import ExitStack

        from ..video_predictor import VideoPredictor

        with ExitStack() as imports:
            predictor = VideoPredictor(runtime, imports)
            predictor.videos(frames, annotations, pending, runtime.result)
    if name == "MOSE-val":
        import zipfile

        submission = runtime.work / "submission.zip"
        with zipfile.ZipFile(
            submission, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for video in videos:
                for path in sorted((runtime.result / video).glob("*.png")):
                    archive.write(path, str(path.relative_to(runtime.result)))
        raise RuntimeError(
            f"Full MOSE GT is server-only. Submit {submission} and use server J; results.json was not overwritten."
        )
    return metric.video_records(
        runtime.result, annotations, videos, per_object=per_object
    )
