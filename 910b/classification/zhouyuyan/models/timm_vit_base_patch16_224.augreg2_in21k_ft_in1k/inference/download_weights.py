#!/usr/bin/env python3
"""Mirror download with resumeable ranges and exact pinned HF hash checks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

MODEL = Path(__file__).resolve().parents[1]
CONFIG = json.loads((MODEL / "inference/model_config.json").read_text())
ROOT = MODEL / "weights"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    ROOT.mkdir(exist_ok=True)
    lock = (ROOT / ".download.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another weight download is already running for this model")
    config_meta, weight_meta = CONFIG["weight_artifacts"]["config.json"], CONFIG["weight_artifacts"]["model.safetensors"]
    config_file = ROOT / "config.json"

    def config_valid():
        if not config_file.exists():
            return False
        data = config_file.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        return len(data) == config_meta["size"] and blob == config_meta["blobId"]

    if not config_valid():
        incoming_config = ROOT / ".config.json.incoming"
        url = "https://hf-mirror.com/{}/resolve/{}/config.json".format(CONFIG["model_id"], CONFIG["revision"])
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--connect-timeout", "10", "--max-time", "60", "--retry", "2",
                        "--output", str(incoming_config), url], check=True)
        data = incoming_config.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if len(data) != config_meta["size"] or blob != config_meta["blobId"]:
            raise RuntimeError("Downloaded model config does not match the pinned HF revision")
        incoming_config.replace(config_file)
    target = ROOT / "model.safetensors"
    expected_sha, total = weight_meta["lfs"]["sha256"], weight_meta["size"]
    if target.exists() and (target.stat().st_size != total or digest(target) != expected_sha):
        raise RuntimeError("Existing complete weight differs from the pinned checkpoint; it was not overwritten")
    if not target.exists():
        # Retain completed ranges after interruption; verify the complete checkpoint before publishing it.
        cache = ROOT / ".mirror-download"
        cache.mkdir(exist_ok=True)
        chunk = 64 * 1024 * 1024
        count = math.ceil(total / chunk)
        started = time.monotonic()

        def part(index):
            start, end = index * chunk, min((index + 1) * chunk, total) - 1
            path, header = cache / ("part-%04d" % index), cache / ("part-%04d.headers" % index)
            required = "bytes %d-%d/%d" % (start, end, total)

            def valid():
                if not path.exists() or path.stat().st_size != end - start + 1 or not header.exists():
                    return False
                values = re.findall(r"^content-range:\s*(.*?)\s*$", header.read_text(errors="replace"), re.I | re.M)
                return bool(values) and values[-1].strip() == required

            if not valid():
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                "--connect-timeout", "10", "--max-time", "180", "--retry", "2",
                                "--retry-delay", "2", "--range", "%d-%d" % (start, end),
                                "--dump-header", str(header), "--output", str(path), CONFIG["weight_mirror"]], check=True)
            if not valid():
                raise RuntimeError("Mirror returned a wrong/incomplete byte range: " + str(index))
            return path

        print("Downloading {:.2f} GB from the verified mirror; {} ranges, 4 connections".format(total / 1e9, count), flush=True)
        parts, completed = {}, 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {pool.submit(part, i): i for i in range(count)}
            for future in as_completed(pending):
                path = future.result()
                parts[pending[future]] = path
                completed += path.stat().st_size
                print("{}/{} ranges; {:.2f}/{:.2f} GB; {:.1f}s".format(
                    len(parts), count, completed / 1e9, total / 1e9, time.monotonic() - started), flush=True)
        incoming = ROOT / ".model.safetensors.incoming"
        print("Combining ranges and checking pinned SHA256...", flush=True)
        sha = hashlib.sha256()
        with incoming.open("wb") as output:
            for index in range(count):
                with parts[index].open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        output.write(block)
                        sha.update(block)
        if incoming.stat().st_size != total or sha.hexdigest() != expected_sha:
            raise RuntimeError("Mirror checkpoint SHA256 mismatch; unverified weights were not published")
        incoming.replace(target)
        if cache.resolve().parent == ROOT.resolve() and cache.name == ".mirror-download":
            shutil.rmtree(cache)
    source = dict(repo_id=CONFIG["model_id"], revision=CONFIG["revision"],
                  artifact_sha256={"config.json": digest(config_file), "model.safetensors": expected_sha},
                  download_transport=dict(mirror=CONFIG["weight_mirror"], matched_pinned_hf_lfs_sha256=True))
    manifest = ROOT / ".source.json.incoming"
    manifest.write_text(json.dumps(source, indent=2) + "\n")
    manifest.replace(ROOT / "source.json")
    print("Weights ready:", ROOT, flush=True)


if __name__ == "__main__":
    main()
