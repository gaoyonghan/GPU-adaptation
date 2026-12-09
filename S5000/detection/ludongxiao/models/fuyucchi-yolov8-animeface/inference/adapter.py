import torch

import animeface_runtime as runtime


def load(root, device, categories, stage):
    model, _ = runtime.load_model(root / "weights/yolov8x6_animeface.pt", device)
    classes = {1: "face"}

    def prepare(path):
        array, shape = runtime.preprocess(path)
        return torch.from_numpy(array), shape

    def decode(raw, shape, image):
        if tuple(shape) != (image["height"], image["width"]):
            raise ValueError(f'Unexpected image dimensions: {image["file_name"]}')
        rows = runtime.predictions(raw, shape, .001, .6, 100)
        return ((int(row[5]) + 1, row[:4], row[4]) for row in rows)

    return model, classes, prepare, decode
