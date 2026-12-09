import functools
import json
import math
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


class ForwardTiming:
    """Synchronized forward calls only; nested calls are counted once."""

    def __init__(self, device="cpu", sync=None, clock=None):
        self.device = str(device)
        self.seconds = 0.0
        self.depth = 0
        self.active = True
        self._sync = sync
        self._clock = clock or time.perf_counter
        self._wrapped = []

    def synchronize(self):
        if self._sync is not None:
            self._sync()
        elif self.device.startswith("musa"):
            import torch

            torch.musa.synchronize(self.device)
        elif self.device.startswith("cuda"):
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)

    @contextmanager
    def forward(self):
        if not self.active or self.depth:
            yield
            return
        self.synchronize()
        start = self._clock()
        self.depth += 1
        try:
            yield
            self.synchronize()
            self.seconds += self._clock() - start
        finally:
            self.depth -= 1

    def call(self, function, *args, **kwargs):
        with self.forward():
            return function(*args, **kwargs)

    def watch(self, owner, name="forward"):
        original = getattr(owner, name)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            return self.call(original, *args, **kwargs)

        self._wrapped.append((owner, name, original))
        setattr(owner, name, measured)

    def close(self):
        for owner, name, original in reversed(self._wrapped):
            setattr(owner, name, original)
        self._wrapped.clear()


def validate_timing(seconds, count):
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("Timing requires a positive integer sample count")
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid forward latency")
    return {
        "total_latency_s": seconds,
        "sample_count": count,
        "avg_latency_ms": seconds * 1000.0 / count,
        "mean_forward_ms_per_image": seconds * 1000.0 / count,
    }


def write_timing(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_forward_timing(
    model_dir, seconds, sample_count, *, paths, run_id=None, publish_full=False
):
    """Always save this run; publish the root summary only for full scored runs."""
    import fcntl
    import uuid

    model_dir = Path(model_dir).resolve()
    value = validate_timing(seconds, sample_count)
    run_id = run_id or uuid.uuid4().hex
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Invalid timing run ID")
    run_dir = paths.RESULT_DIR / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_timing(run_dir / "inference_time.json", {model_dir.name: value})
    if publish_full:
        target = paths.RESULT_DIR / "inference_time.json"
        descriptor = os.open(paths.RESULT_DIR, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            contents = json.loads(target.read_text()) if target.exists() else {}
            if not isinstance(contents, dict):
                raise ValueError("inference_time.json must be a model-keyed object")
            contents[model_dir.name] = value
            write_timing(target, contents)
        finally:
            os.close(descriptor)
    return value
