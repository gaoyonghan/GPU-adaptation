"""Serve ViTPose predictions for images with caller-supplied person boxes."""

import argparse
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Annotated

import uvicorn
from device_runtime import select_device
from fastapi import FastAPI, HTTPException
from PIL import Image
from predict import VitPosePredictor
from pydantic import Base64Bytes, BaseModel, Field, FiniteFloat

PositiveSize = Annotated[FiniteFloat, Field(gt=0)]
Box = tuple[FiniteFloat, FiniteFloat, PositiveSize, PositiveSize]


class PoseRequest(BaseModel):
    image_base64: Base64Bytes
    boxes: Annotated[list[Box], Field(min_length=1)]


def create_app(predictor: VitPosePredictor) -> FastAPI:
    app = FastAPI(title="ViTPose Base Simple")
    device_lock = Lock()

    @app.post("/predict")
    def predict(request: PoseRequest):
        try:
            with Image.open(BytesIO(request.image_base64)) as source:
                image = source.convert("RGB")
        except (OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=422, detail="Invalid image") from exc

        boxes = [list(box) for box in request.boxes]
        with device_lock:
            poses, seconds = predictor.predict([image], [boxes])
        return {
            "poses": [
                {
                    name: pose[name].tolist()
                    for name in ("keypoints", "scores", "labels")
                }
                for pose in poses[0]
            ],
            "forward_seconds": seconds,
        }

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    weights = Path(__file__).resolve().parents[1] / "weights"
    predictor = VitPosePredictor(weights, select_device(args.device))
    uvicorn.run(create_app(predictor), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
