import torch

from run_smoke import decode_output, postprocess, preprocess
from smoke_runtime import load_model


def load(root, device, categories, stage):
    weights = root / "weights"
    model = load_model(weights / "model.pt", device, weights / "provenance.json")

    def prepare(path):
        array, transform = preprocess(path)
        return torch.from_numpy(array), transform

    def decode(raw, transform, image):
        output = decode_output(raw, torch).detach().cpu().numpy()
        return ((1, row["bbox_xyxy"], row["score"]) for row in postprocess(output, transform, .001, .6, 300))

    return model, {1: "smoke"}, prepare, decode
