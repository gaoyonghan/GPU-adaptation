"""JSON-lines image classification service; one loaded model per process."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from classification_runtime.api import load_predictor


def serve(predictor, input_root, input_stream, output_stream):
    root = Path(input_root).resolve()
    for line in input_stream:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            path = Path(request["image"])
            if path.is_absolute():
                raise ValueError("image must be relative to --input-root")
            image = (root / path).resolve()
            if not image.is_relative_to(root):
                raise ValueError("image escapes --input-root")
            with contextlib.redirect_stdout(sys.stderr):
                prediction = predictor.predict(image)
            response = {"id": request_id, "prediction": prediction}
        except Exception as error:
            response = {"id": request_id, "error": str(error)}
        output_stream.write(
            json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n"
        )
        output_stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model directory name")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if Path(args.model).name != args.model or args.model in (".", ".."):
        parser.error("Invalid model name")
    model = Path(__file__).resolve().parent / "models" / args.model
    with contextlib.redirect_stdout(sys.stderr):
        predictor = load_predictor(model, device=args.device, require_data=False)
        predictor.__enter__()
    try:
        serve(predictor, args.input_root, sys.stdin, sys.stdout)
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
