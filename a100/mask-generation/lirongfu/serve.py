"""One resident model per process, receiving sequential JSON-lines requests."""

import argparse
import contextlib
import json
import sys
from pathlib import Path


def serve_requests(predictor, requests, responses):
    for line in requests:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            value = predictor.predict(request)
            response = {"id": request_id, "prediction": value}
        except Exception as error:
            response = {"id": request_id, "error": str(error)}
        responses.write(
            json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n"
        )
        responses.flush()


def serve(model, device, requests, responses, open_model=None):
    if open_model is None:
        from mask_runtime.api import open_predictor

        open_model = open_predictor
    model_dir = Path(__file__).resolve().parent / "models" / model
    with contextlib.redirect_stdout(sys.stderr):
        with open_model(model_dir, device=device) as predictor:
            serve_requests(predictor, requests, responses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if Path(args.model).name != args.model or args.model in (".", ".."):
        parser.error("Invalid model directory name")
    serve(args.model, args.device, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
