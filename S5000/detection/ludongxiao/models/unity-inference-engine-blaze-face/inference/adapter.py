import numpy as np
import torch

from blazeface_runtime import load_model
from run_blazeface import postprocess, preprocess


def load(root, device, categories, stage):
    weights = root / "weights"
    model = load_model(weights / "blaze_face_short_range.onnx", device)
    anchors = np.loadtxt(weights / "anchors.csv", delimiter=",", dtype=np.float32)
    if anchors.shape != (896, 4):
        raise ValueError("Unexpected anchor shape.")

    def prepare(path):
        array, transform = preprocess(path)
        return torch.from_numpy(array), transform

    def decode(raw, transform, image):
        rows = postprocess(raw["regressors"].detach().cpu().numpy(),
                           raw["classificators"].detach().cpu().numpy(), anchors, transform, .001, .3, 100)
        return ((1, row["bbox_xyxy"], row["score"]) for row in rows)

    return model, {1: "face"}, prepare, decode
