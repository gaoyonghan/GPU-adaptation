"""Fetch only the public Birds525 test split, with verified provenance."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from PIL import Image
from download_assets import fetch_asset

MODEL = Path(__file__).resolve().parents[1]
CONFIG = json.loads((MODEL / "inference/model_config.json").read_text())


def normalized(name):
    return " ".join(name.split()).casefold()


def inspect_test(root, labels):
    mapping = {normalized(name): int(index) for index, name in labels.items()}
    if len(mapping) != 525:
        raise RuntimeError("Ambiguous/non-525 model label space")
    directories = [path for path in (root / "test").iterdir() if path.is_dir()]
    if len(directories) != 525 or {normalized(p.name) for p in directories} != set(mapping):
        unknown = [p.name for p in directories if normalized(p.name) not in mapping]
        missing = [name for name in labels.values() if normalized(name) not in {normalized(p.name) for p in directories}]
        raise RuntimeError("Test labels differ from the model: " + str(dict(unknown=unknown, missing=missing)))
    counts, sizes = Counter(), Counter()
    for directory in directories:
        for path in directory.iterdir():
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                with Image.open(path) as image:
                    image.load()
                    sizes[str(image.size)] += 1
                counts[directory.name] += 1
    if sum(counts.values()) != 2625 or set(counts.values()) != {5}:
        raise RuntimeError("Expected exactly 525 classes with 5 test images each")
    return dict(images=2625, classes=525, images_per_class=5, image_sizes=dict(sizes),
                folder_to_model_id={p.name: mapping[normalized(p.name)] for p in directories},
                mapping_rule="casefold and collapse whitespace only; no fuzzy species matching")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".prepare.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    labels = json.loads((MODEL / "weights/config.json").read_text())["id2label"]
    source_config = CONFIG["dataset_source"]
    existing = root / "meta/source.json"
    if (root / "test").exists():
        if not existing.exists() or json.loads(existing.read_text())["archive_sha256"] != source_config["archive"]["lfs"]["sha256"]:
            raise RuntimeError("An existing test directory has different or missing provenance; it was not overwritten")
        inspect_test(root, labels)
        print("Dataset ready:", root, flush=True)
        raise SystemExit(0)
    archive = root / ".downloads/test.tar.gz"
    url = "https://hf-mirror.com/datasets/{}/resolve/{}/data/test.tar.gz?download=true".format(source_config["repo_id"], source_config["revision"])
    fetch_asset(url, archive, source_config["archive"])
    with tempfile.TemporaryDirectory(prefix=".prepare-test-", dir=root) as temporary:
        stage = Path(temporary)
        with tarfile.open(archive, "r:gz") as stream:
            for member in stream.getmembers():
                parts = PurePosixPath(member.name).parts
                if not parts or parts[0] != "test" or ".." in parts or member.name.startswith("/"):
                    raise RuntimeError("Archive contains a path outside its test split")
                target = stage.joinpath(*parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with stream.extractfile(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                else:
                    raise RuntimeError("Only regular test images and directories are permitted")
        info = inspect_test(stage, labels)
        (stage / "test").rename(root / "test")
    info.update(repo_id=source_config["repo_id"], revision=source_config["revision"], split="test",
                original_source="Kaggle gpiosenka/100-bird-species (via a pinned HF mirror)",
                archive_sha256=source_config["archive"]["lfs"]["sha256"])
    (root / "meta").mkdir(exist_ok=True)
    (root / "meta/source.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Dataset ready:", root, "2625 test images / 525 classes", flush=True)
