import json
from pathlib import Path


def read_sources(model_dir, owner_dir):
    manifest = json.loads((Path(model_dir) / "inference/sources.json").read_text())
    return {
        virtual: (Path(owner_dir) / filename).read_text()
        for virtual, filename in manifest.items()
    }
