import os


def labels(model):
    config = getattr(model, "config", None)
    raw = getattr(config, "id2label", None) or {}
    if raw:
        return {int(key): str(value) for (key, value) in raw.items()}
    count = (
        getattr(config, "num_labels", None)
        or getattr(config, "num_classes", None)
        or getattr(model, "num_classes", 0)
    )
    return {index: str(index) for index in range(count)}


def logits(output):
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict):
        return output["logits"]
    return output


def image(value):
    from PIL import Image

    if isinstance(value, Image.Image):
        return value
    if isinstance(value, (str, os.PathLike)):
        with Image.open(value) as image:
            return image.copy()
    raise TypeError("Expected a PIL image or image-file path")
