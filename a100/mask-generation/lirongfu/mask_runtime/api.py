"""User-input prediction API independent of benchmark labels and datasets.

Image requests contain image plus point/box/text; video requests contain a
frame directory and user-provided initial masks. No ground-truth scoring is
performed. Backend capabilities are explicit, not silently substituted.
"""

import uuid
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from .imports import native_source_path as native_source_path

CAPABILITIES = {
    "sam_hf": ("image-point", "image-box"),
    "medical": ("image-box",),
    "finegrain": ("image-box",),
    "gold": ("image-text",),
    "video": ("video-mask",),
    "sec": ("video-mask",),
    "sam31": ("video-mask",),
    "slim_onnx": ("image-point",),
    "sam3_onnx": ("image-point",),
    "falcon": ("image-text",),
}


def video_predictions(output, *, per_object=False):
    """Read palette frames or SeC's video/object_id/frame binary masks."""
    import numpy as np
    from PIL import Image

    from .backends.points import encode_mask

    frames = {}
    for path in sorted(Path(output).rglob("*.png")):
        relative = path.relative_to(output)
        with Image.open(path) as image:
            labels = np.asarray(image)
        if per_object:
            if len(relative.parts) != 3 or not relative.parent.name.isdigit():
                raise ValueError(
                    f"Invalid per-object video prediction path: {relative}"
                )
            frame = str(relative.parent.parent / relative.name)
            objects = {str(int(relative.parent.name)): encode_mask(labels != 0)}
        else:
            frame = str(relative)
            objects = {
                str(int(label)): encode_mask(labels == label)
                for label in np.unique(labels)
                if label
            }
        frames.setdefault(frame, {}).update(objects)
    return [
        {"frame": frame, "objects": objects}
        for frame, objects in sorted(frames.items())
    ]


def validate_request(context, request):
    if not isinstance(request, dict):
        raise ValueError("Request must be an object")
    kind = request.get("kind")
    if kind not in CAPABILITIES[context.spec["backend"]]:
        raise NotImplementedError(
            f"{context.spec['key']} does not provide {kind!r} through this API; supported: {CAPABILITIES[context.spec['backend']]}"
        )
    if kind.startswith("image-"):
        path = context.paths.project_path(request["image"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if kind == "image-point" and (len(request.get("point", [])) != 2):
            raise ValueError("point requires [x, y]")
        if kind == "image-box" and len(request.get("box", [])) != 4:
            raise ValueError("box requires [x0, y0, x1, y1]")
        if kind == "image-text" and not request.get("text"):
            raise ValueError("text is required")
    else:
        for key in ("frames_dir", "initial_masks_dir"):
            if not context.paths.project_path(request[key]).is_dir():
                raise FileNotFoundError(request[key])
    return kind


def create_predictor(runtime, imports):
    from .falcon_predict import FalconPredictor
    from .node_predictor import NodePredictor
    from .predictors import load_image_predictor
    from .video_predictor import VideoPredictor

    backend = runtime.context.spec["backend"]
    if backend in {"video", "sec", "sam31"}:
        return VideoPredictor(runtime, imports)
    if backend in {"slim_onnx", "sam3_onnx"}:
        predictor = NodePredictor(runtime)
        imports.callback(predictor.close)
        return predictor
    if backend == "falcon":
        return FalconPredictor(runtime, imports)
    return load_image_predictor(runtime, imports)


class RequestSession:
    """Load one model once and use it for sequential, independent requests."""

    def __init__(self, context, args):
        self.context, self.args = context, args
        self.resources = ExitStack()

    def __enter__(self):
        import tempfile

        from .checkpoint import Runtime
        from .device import validate_device

        validate_device(self.context.spec, self.args.device)
        try:
            directory = self.resources.enter_context(
                tempfile.TemporaryDirectory(prefix="mask-request-")
            )
            self.args.work_dir = Path(directory) / "work"
            self.runtime = Runtime(self.args, self.context, require_data=False).unpack()
            self.resources.callback(self.runtime.forward_timing.close)
            self.predictor = create_predictor(self.runtime, self.resources)
            return self
        except BaseException:
            self.resources.close()
            raise

    def predict(self, request):
        kind = validate_request(self.context, request)
        if kind == "video-mask":
            return self._video(request)
        from PIL import Image

        from .backends.points import encode_mask

        path = self.context.paths.project_path(request["image"])
        self.runtime.forward_timing.seconds = 0.0
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        predictions = self.predictor.image(image, request)
        return {
            "model": self.context.spec["key"],
            "kind": kind,
            "predictions": [
                mask if isinstance(mask, dict) else encode_mask(mask)
                for mask in predictions
            ],
            "width": image.width,
            "height": image.height,
            "forward_latency_s": self.runtime.forward_timing.seconds,
            "sample_count": 1,
        }

    def _video(self, request):
        import tempfile

        frames = self.context.paths.project_path(request["frames_dir"])
        initial = self.context.paths.project_path(request["initial_masks_dir"])
        videos = request.get("videos") or sorted(
            p.name for p in frames.iterdir() if p.is_dir()
        )
        with tempfile.TemporaryDirectory(dir=self.runtime.result) as folder:
            self.predictor.timer.configure(Path(folder) / "timing.json")
            self.predictor.videos(frames, initial, videos, Path(folder))
            predictions = video_predictions(
                folder, per_object=self.context.spec["backend"] == "sec"
            )
        units = self.predictor.timer.JOURNAL.units
        missing = [video for video in videos if "video:" + video not in units]
        if missing:
            raise RuntimeError(f"Videos have no completed inference timing: {missing}")
        timing = [units["video:" + video] for video in videos]
        return {
            "model": self.context.spec["key"],
            "kind": "video-mask",
            "frames": predictions,
            "forward_latency_s": sum(row["total_latency_s"] for row in timing),
            "sample_count": sum(row["sample_count"] for row in timing),
        }

    def __exit__(self, *error):
        self.predictor = None
        return self.resources.__exit__(*error)


def open_predictor(model_dir, *, device="cuda"):
    from .context import ModelContext

    context = ModelContext(model_dir)
    args = SimpleNamespace(
        device=device,
        batch_size=context.spec.get("batch_size"),
        max_samples=1,
        work_dir=None,
        keep_work=False,
        check=False,
        evaluate=False,
        run_id=uuid.uuid4().hex,
        request=True,
    )
    return RequestSession(context, args)


def predict(model_dir, request, *, device="cuda"):
    with open_predictor(model_dir, device=device) as predictor:
        return predictor.predict(request)


def predict_request(context, args, request):
    validate_request(context, request)
    with RequestSession(context, args) as predictor:
        return predictor.predict(request)
