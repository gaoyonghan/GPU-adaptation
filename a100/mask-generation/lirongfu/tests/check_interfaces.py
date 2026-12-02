"""Check every mask entry and run mock regressions; no real inference."""

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

OWNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWNER))
from mask_runtime.cli import parse_args
from mask_runtime.context import ModelContext


def main():
    models = sorted((OWNER / "models").iterdir())
    assert len(models) == 16
    contexts = []
    for model in models:
        context = ModelContext(model)
        contexts.append(context)
        parsed = parse_args(context, [])
        assert (
            parsed.batch_size == context.spec.get("batch_size") and not parsed.evaluate
        )
        assert not (model / "inference/model_spec.json").exists()
        result = subprocess.run(
            [sys.executable, "-B", str(model / "inference.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--request" in result.stdout and "--evaluate" in result.stdout
        for p in (model / "inference").glob("*.py"):
            ast.parse(p.read_text())
    assert len({c.paths.MODEL_DIR for c in contexts}) == 16
    for relative, entry in json.loads(
        (OWNER / "sources/manifest.json").read_text()
    ).items():
        p = OWNER / relative
        assert hashlib.sha256(p.read_bytes()).hexdigest() == entry["sha256"]
        if p.suffix == ".py":
            ast.parse(p.read_text())
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("test_regressions.py"))],
        check=True,
    )
    print(
        "Passed: 16 isolated model contexts, shared parser and mock regression tests. No real model inference."
    )


if __name__ == "__main__":
    main()
