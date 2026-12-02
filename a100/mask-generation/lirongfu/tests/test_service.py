"""Check resident loading, request failures and JSON responses with a fake model."""

import importlib.util
import io
import json
from pathlib import Path

OWNER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mask_service", OWNER / "serve.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main():
    calls = []

    class Predictor:
        def __enter__(self):
            calls.append("loaded")
            return self

        def __exit__(self, *args):
            calls.append("closed")

        def predict(self, request):
            calls.append(request["id"])
            return {"mask": "rle", "image_size": [4, 4]}

    source = io.StringIO(
        '{"id":1,"kind":"image-point","image":"a.png","point":[1,1]}\ninvalid\n{"id":2}\n'
    )
    output = io.StringIO()
    module.serve(
        "fixture", "cpu", source, output, open_model=lambda *a, **kw: Predictor()
    )
    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert responses[0]["prediction"]["mask"] == "rle"
    assert "error" in responses[1]
    assert calls == ["loaded", 1, 2, "closed"]
    assert responses[2]["id"] == 2
    print("PASS resident mask service protocol; no real model started")


if __name__ == "__main__":
    main()
