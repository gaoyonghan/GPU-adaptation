import numpy as np


def prepare_image(image):
    # The published dataset contains square 96 px images. Keras CenterCrop
    # upsamples these to 224 px using bilinear half-pixel coordinates.
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    if rgb.shape != (96, 96, 3):
        raise ValueError(f'Unexpected Visual_Emotional_Analysis image size: {rgb.shape}')
    coords = np.maximum((np.arange(224, dtype=np.float32) + .5) * np.float32(96 / 224) - .5, 0)
    lo = coords.astype(np.int32)
    hi = np.minimum(lo + 1, 95)
    w = (coords - lo.astype(np.float32))[:, None]
    rows = rgb[:, lo] + (rgb[:, hi] - rgb[:, lo]) * w
    resized = rows[lo] + (rows[hi] - rows[lo]) * w[:, None]
    return (resized * np.float32(1 / 127.5) - 1).T
