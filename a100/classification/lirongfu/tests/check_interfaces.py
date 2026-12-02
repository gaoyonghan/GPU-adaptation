"""Run classification regression tests without datasets, weights or GPUs."""

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    owner = Path(__file__).resolve().parents[1]
    manifest = json.loads((owner / "sources/manifest.json").read_text())
    for relative, entry in manifest.items():
        p = owner / relative
        assert hashlib.sha256(p.read_bytes()).hexdigest() == entry["sha256"], relative
        if p.suffix == ".py":
            ast.parse(p.read_text())
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "discover",
            "-s",
            str(owner / "tests"),
            "-p",
            "test_*.py",
            "-v",
        ],
        check=True,
    )
    print(
        "Classification regression checks passed; no real model inference or existing result writes."
    )


if __name__ == "__main__":
    main()
