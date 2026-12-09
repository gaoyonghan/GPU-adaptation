"""Index the pinned Danbooru release in published post order."""

import json
from pathlib import Path
import tarfile


def bundle_records(data_dir, expected_count):
    items = [json.loads(line) for line in (data_dir / "general_tags.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [int(row["id"]) for row in items]
    if len(items) != expected_count or ids != sorted(set(ids)):
        raise ValueError("Complete release membership or order differs")
    references = {}
    for row in items:
        archive_name, image_name = row["shard"], row["member"]
        if Path(archive_name).name != archive_name or Path(image_name).name != image_name:
            raise ValueError("Unexpected archive path in the manifest")
        if Path(image_name).stem != row["id"] or not isinstance(row["tags"], list):
            raise ValueError("Image ID or general tags differ")
        references.setdefault(archive_name, set()).add(image_name)
    offsets = {}
    for archive_name, expected in sorted(references.items()):
        with tarfile.open(data_dir / archive_name, "r:") as archive:
            found = {member.name: (member.offset_data, member.size) for member in archive
                     if member.isfile() and not member.name.endswith(".txt")}
        if set(found) != expected:
            raise ValueError(f"Archive coverage mismatch: {archive_name}")
        offsets[archive_name] = found
    for row in items:
        archive_name = row["shard"]
        yield row, (data_dir / archive_name, *offsets[archive_name][row["member"]])
