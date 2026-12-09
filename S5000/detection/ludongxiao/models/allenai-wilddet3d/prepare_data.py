"""Create an official-validation workspace for one WildDet3D inference shard."""

import argparse
import json
from pathlib import Path


def prepare(data, run, index, shards, limit):
    source = data / "annotations/InTheWild_v3_val.json"
    truth = json.loads(source.read_bytes())
    images = sorted(truth["images"], key=lambda row: row["id"])
    assert len(images) == 2470
    selected = images[index::shards][:limit]
    ids = {row["id"] for row in selected}

    workspace = run / "workspace/data/in_the_wild"
    annotation = workspace / "annotations/InTheWild_v3_val.json"
    annotation.parent.mkdir(parents=True)
    for name in ("images", "camera", "depth"):
        (workspace / name).symlink_to((data / name).resolve(), target_is_directory=True)
    subset = dict(truth, images=selected, annotations=[row for row in truth["annotations"] if row["image_id"] in ids])
    annotation.write_text(json.dumps(subset))
    (run / "expected_ids.json").write_text(json.dumps(sorted(ids)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("shards", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    prepare(args.data, args.run, args.index, args.shards, args.limit)
