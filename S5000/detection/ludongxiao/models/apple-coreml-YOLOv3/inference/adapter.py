import torch

from coreml_yolov3_torch import CoreMLYOLOv3
from run_yolov3 import postprocess, preprocess


def load(root, device, categories, stage):
    model = CoreMLYOLOv3(root / "weights/YOLOv3.mlmodel").to(device).eval()
    ids = sorted(item["id"] for item in categories)
    classes = {item["id"]: item["name"] for item in categories}
    if len(ids) != 80 or len(set(ids)) != len(model.class_names):
        raise ValueError("Expected the author's 80 classes in canonical COCO order.")

    def prepare(path):
        image, transform = preprocess(path, "letterbox", model.input_scale)
        return torch.from_numpy(image), transform

    def decode(raw, transform, image):
        rows = postprocess(raw["raw_confidence"].detach().cpu().numpy(),
                           raw["raw_coordinates"].detach().cpu().numpy(), transform, .001, .6, 100)
        return ((ids[row["class_index"]], row["bbox_xyxy"], row["score"]) for row in rows)

    return model, classes, prepare, decode
