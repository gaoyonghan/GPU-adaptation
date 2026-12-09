from PIL import Image

from rfdetr_runtime import CLASSES, load_model, postprocess, preprocess


def load(root, device, categories, stage):
    model, _, _ = load_model(device, root / "weights")
    classes = dict(enumerate(CLASSES))

    def prepare(path):
        with Image.open(path) as image:
            return preprocess(image, 560), image.size

    def decode(raw, size, image):
        if size != (image["width"], image["height"]):
            raise ValueError(f'Unexpected image dimensions: {image["file_name"]}')
        result = postprocess(raw, image["height"], image["width"], 0.0)
        return zip(result["labels"].tolist(), result["boxes"].tolist(), result["scores"].tolist())

    return model, classes, prepare, decode
