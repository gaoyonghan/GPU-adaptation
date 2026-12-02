from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative_member(root, name):
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or any(x in ("", ".", "..") for x in name.split("/"))
        or "\\" in name
    ):
        raise ValueError(f"Unsafe bundle member: {name}")
    return root.joinpath(*path.parts)


def atomic_json(path, value):
    temporary = Path(path).with_suffix(Path(path).suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    temporary.replace(path)
