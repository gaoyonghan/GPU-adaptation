"""Protocol checks without loading model weights."""

import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

OWNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWNER))
spec = importlib.util.spec_from_file_location(
    "classification_service", OWNER / "serve.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main():
    calls = []

    class Predictor:
        def predict(self, image):
            calls.append(image)
            return {"pred_id": 1, "label": "fixture"}

    with tempfile.TemporaryDirectory(
        prefix="classification-service-test-"
    ) as directory:
        output = io.StringIO()
        requests = io.StringIO(
            '\n{"id":1,"image":"sample.png"}\n{"id":2,"image":"../escape.png"}\ninvalid\n'
        )
        module.serve(Predictor(), directory, requests, output)
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        assert responses[0]["prediction"]["pred_id"] == 1
        assert "error" in responses[1] and "error" in responses[2]
        assert calls == [Path(directory) / "sample.png"]
        assert not list(Path(directory).iterdir())
    print("PASS JSON-lines classification service protocol; no model loaded")


if __name__ == "__main__":
    main()
