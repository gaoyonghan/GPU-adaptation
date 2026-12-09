"""Model-context based Python API for independent classifiers."""

from .checkpoint import RuntimeBundle
from .context import ModelContext
from .predictor import Predictor
from .sources import read_sources


def open_checkpoint(context, checkpoint_path=None, *, require_data=True):
    from .byte_loader import load_portable_bundle

    sources = read_sources(context.MODEL_DIR, context.MODEL_DIR.parents[1])
    return RuntimeBundle(
        context,
        {"model_key": context.MODEL_DIR.name},
        sources,
        checkpoint_path,
        loader=load_portable_bundle if context.legacy_byte_loader else None,
        require_data=require_data,
    )


def load_predictor(model_dir, *, device="cuda", checkpoint=None, require_data=False):
    context = (
        model_dir
        if isinstance(model_dir, ModelContext)
        else ModelContext.from_model_dir(model_dir)
    )
    runtime = open_checkpoint(context, checkpoint, require_data=require_data)
    return Predictor(runtime, device=device)


def predict(model_dir, image, *, device="cuda", checkpoint=None, model=None):
    """Predict a caller image without requiring a benchmark or writing results."""
    if model is not None:
        return model.predict(image)
    with load_predictor(model_dir, device=device, checkpoint=checkpoint) as predictor:
        return predictor.predict(image)


checkpoint = open_checkpoint
