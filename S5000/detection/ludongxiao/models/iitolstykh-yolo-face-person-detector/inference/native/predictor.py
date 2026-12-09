"""Model-specific predictor and synchronized NPU timing."""
from pathlib import Path
import json
from typing import Any

from PIL import Image


COCO80_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def load_ultralytics_predictor(spec: dict[str, Any], weight: Path, device: str, dtype: str):
    import torch
    from ultralytics import YOLO
    from npu_predictor import AscendPredictor

    model = YOLO(str(weight))
    names = detector_names(model, weight.parent)

    def predict(image: Image.Image) -> list[tuple[list[float], float, int]]:
        result = model.predict(
            source=image, imgsz=int(spec["protocol"]["input_size"]), conf=0.001, iou=0.7,
            max_det=300, device=torch.device(device), half=dtype == "float16", verbose=False, predictor=AscendPredictor,
        )[0]
        predict.timing = model.predictor.timing
        if result.boxes is None:
            return []
        return [
            (box, float(score), int(label))
            for box, score, label in zip(
                result.boxes.xyxy.detach().cpu().tolist(),
                result.boxes.conf.detach().cpu().tolist(),
                result.boxes.cls.detach().cpu().tolist(),
            )
        ]

    return names, predict

def detector_names(model: Any, model_dir: Path) -> dict[int, str]:
    raw_names = model.names
    names = {int(key): str(value) for key, value in (raw_names.items() if isinstance(raw_names, dict) else enumerate(raw_names))}
    if names and all(value.strip() == str(key) for key, value in names.items()):
        config_path = model_dir / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            configured = config.get("names")
            if isinstance(configured, dict):
                names = {int(key): str(value) for key, value in configured.items()}
        elif len(names) == 80:
            names = dict(enumerate(COCO80_NAMES))
    return names
