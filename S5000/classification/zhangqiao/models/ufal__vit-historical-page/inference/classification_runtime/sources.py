import json
from pathlib import Path


def read_sources(model_dir, owner_dir):
    manifest = json.loads((Path(model_dir) / "inference/sources.json").read_text())
    return {
        virtual: read_source(model_dir, owner_dir, filename)
        for virtual, filename in manifest.items()
    }


def read_source(model_dir, owner_dir, filename):
    path = Path(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid source path: {filename}")
    if path.parts[:2] == ("inference", "sources"):
        root = Path(model_dir)
    elif path.parts[:2] == ("sources", "readable"):
        root = Path(owner_dir)
    else:
        raise ValueError(f"Invalid source root: {filename}")
    return (root / path).read_text(encoding="utf-8")
