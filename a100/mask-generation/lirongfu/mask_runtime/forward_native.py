"""Timing hooks used by the maintained native runners."""

import functools as _ft_functools
import inspect as _native_inspect
import os as _ft_os
from pathlib import Path as _FTPath

from mask_runtime.timing import ForwardTiming, TimingJournal

JOURNAL = None


def configure(path):
    global JOURNAL
    JOURNAL = TimingJournal(path)


TIMER = ForwardTiming("cuda")
TIMER.active = False
COUNT = 0


def begin():
    global COUNT
    TIMER.seconds = 0.0
    TIMER.active = True
    COUNT = 0


def finish(key, count=None):
    TIMER.active = False
    count = COUNT if count is None else int(count)
    if count > 0:
        journal = JOURNAL or TimingJournal(_ft_os.environ["FORWARD_JOURNAL"])
        journal.put(key, TIMER.seconds, count)


def timed_forward(function):
    @_ft_functools.wraps(function)
    def wrapped(*args, **kwargs):
        return TIMER.call(function, *args, **kwargs)

    return wrapped


def video_unit(function):
    @_ft_functools.wraps(function)
    def wrapped(*args, **kwargs):
        values = _native_inspect.signature(function).bind(*args, **kwargs).arguments
        video = values["video_name"]
        frames = _FTPath(values["base_video_dir"]) / video
        count = sum(p.suffix.lower() in {".jpg", ".jpeg"} for p in frames.iterdir())
        begin()
        try:
            result = function(*args, **kwargs)
        except BaseException:
            TIMER.active = False
            raise
        finish("video:" + video, count)
        return result

    return wrapped


def gold_forward(model, batch):
    global COUNT
    output = TIMER.call(model, batch)
    # One image-text query, irrespective of number of masks/annotators.
    COUNT += sum(len(stage.img_ids) for stage in batch.find_inputs)
    return output


def watch_falcon(engine):
    # Install AFTER engine construction / CUDA-graph capture. Time graph replay
    # as well as eager prefill; never instrument the body of a captured graph.
    TIMER.watch(engine, "_decode_forward")
    for name in (
        "forward",
        "sample_bbox",
        "get_segm_tokens",
        "upsample_single_img_features",
    ):
        TIMER.watch(engine.model, name)
