import fcntl
import hashlib
import json
from pathlib import Path
from download_assets import fetch_asset

MODEL = Path(__file__).resolve().parents[1]
CONFIG = json.loads((MODEL / "inference/model_config.json").read_text())


if __name__ == "__main__":
    root = MODEL / "weights"
    root.mkdir(exist_ok=True)
    lock = (root / ".download.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name, metadata in CONFIG["weight_artifacts"].items():
        url = "https://hf-mirror.com/{}/resolve/{}/{}?download=true".format(CONFIG["model_id"], CONFIG["revision"], name)
        url = CONFIG.get("mirror_urls", {}).get(name, url)
        fetch_asset(url, root / name, metadata)
    def sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    source = dict(repo_id=CONFIG["model_id"], revision=CONFIG["revision"],
                  artifact_sha256={name: sha256(root / name) for name in CONFIG["weight_artifacts"]},
                  weight_mirror_urls=CONFIG.get("mirror_urls", {}))
    (root / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    print("Weights ready:", root, flush=True)
