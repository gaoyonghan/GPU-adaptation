#!/usr/bin/env python3
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

REVISION = "b09fdef86a3f9d4bf974ccaa5c87dcf846d3a2fd"
REPO_ID = "p1atdev/wd-swinv2-tagger-v3-hf"
FILES = {
    "config.json": (668501, "c1de735ea38030b120510c1a386a58c683c9735f7c72f2888d20cbaa79feb1b3"),
    "preprocessor_config.json": (470, "105227877ad448517637f53d0ae19f6ba9d13a0d396b54a76a6d983c932744de"),
    "model.safetensors": (196115266, "7bfedc756a76de174ea76a9d6a72b054d2c7e8780a81d803f5c9f545382b4989"),
}


def matches(path, expected_size, expected_hash):
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest() == expected_hash


def download(endpoint, folder, name, size, digest):
    target = folder / name
    if target.exists():
        if not matches(target, size, digest):
            raise RuntimeError(f"Existing {name} failed verification. Inspect it before downloading again.")
        print(f"Verified existing {name}", flush=True)
        return

    partial = target.with_name(target.name + ".partial")
    url = f"{endpoint.rstrip('/')}/{REPO_ID}/resolve/{REVISION}/{name}?download=true"
    last_error = None
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= size:
            if matches(partial, size, digest):
                break
            partial.unlink()
            offset = 0
        headers = {"User-Agent": "huggingface_hub/0.36.2; bird-species-classifier-download", "Accept": "*/*"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        print(f"Downloading {name}, attempt {attempt + 1}/3.", flush=True)
        try:
            with urlopen(Request(url, headers=headers), timeout=30) as response:
                if response.status == 206:
                    content_range = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                    )
                    if (
                        content_range is None
                        or int(content_range[1]) != offset
                        or int(content_range[3]) != size
                        or int(content_range[2]) >= size
                    ):
                        raise RuntimeError("Unexpected download range.")
                elif response.status == 200:
                    offset = 0
                else:
                    raise RuntimeError(f"Unexpected HTTP status {response.status}.")
                mode = "ab" if offset else "wb"
                next_report = offset + 32 * 1024**2
                with partial.open(mode) as output:
                    for block in iter(lambda: response.read(1024**2), b""):
                        if offset + len(block) > size:
                            raise RuntimeError("Download is larger than the pinned file.")
                        output.write(block)
                        offset += len(block)
                        if offset >= next_report:
                            print(f"  {offset / 10**6:.1f}/{size / 10**6:.1f} MB", flush=True)
                            next_report = offset + 32 * 1024**2
                    output.flush()
                    os.fsync(output.fileno())
            if matches(partial, size, digest):
                break
            if offset == size:
                partial.unlink()
                raise RuntimeError("Downloaded file failed SHA-256 verification.")
            raise OSError("Download stopped before the end of the file.")
        except (OSError, RuntimeError) as error:
            last_error = error
            status = getattr(error, "code", None)
            detail = f"HTTP {status}" if status else type(error).__name__
            print(f"  Transfer incomplete ({detail}).", flush=True)
            if attempt < 2:
                time.sleep(2 ** attempt)
    if not matches(partial, size, digest):
        raise RuntimeError(f"Could not download and verify {name}. Retry or select another --endpoint.") from last_error
    os.replace(partial, target)
    print(f"Verified {name}: {size:,} bytes, SHA-256 {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download and verify the pinned p1atdev/wd-swinv2-tagger-v3-hf files.")
    parser.add_argument("--weights-dir", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    folder = args.weights_dir.resolve()
    if args.verify_only:
        for name, (size, digest) in FILES.items():
            if not matches(folder / name, size, digest):
                raise RuntimeError(f"Missing or unverified file: {folder / name}")
            print(f"SHA-256 OK: {name}", flush=True)
        return

    folder.mkdir(parents=True, exist_ok=True)
    result_root = Path(__file__).resolve().parents[1] / "result"
    result_root.mkdir(parents=True, exist_ok=True)
    with (result_root / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, (size, digest) in FILES.items():
            download(args.endpoint, folder, name, size, digest)
        (folder / "SHA256SUMS").write_text(
            "".join(f"{digest}  {name}\n" for name, (_, digest) in FILES.items()),
            encoding="utf-8",
        )
    print(f"All model files are ready in {folder}", flush=True)


if __name__ == "__main__":
    main()
