"""Fetch and verify the exact files listed in the released Camie validation manifest."""

import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
import http.client
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

MANIFEST_SHA = "d1aad7975cb31a25a237f489a7036b38af6e584da5e5ecd2597f1bbf33bf616d"


def fingerprint(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest() if hasattr(hashlib, "file_digest") else digest_stream(stream, algorithm)


def digest_stream(stream, algorithm):
    digest = hashlib.new(algorithm)
    for block in iter(lambda: stream.read(1024**2), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256(path):
    return fingerprint(path, "sha256")


def load_manifest(path):
    if not path.is_file() or path.is_symlink() or sha256(path) != MANIFEST_SHA:
        raise ValueError(f"Camie validation manifest missing or checksum differs: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 20116 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected validation manifest size or duplicate IDs")
    return rows


def original_name(row):
    url = urlparse(row["file_url"])
    name = Path(url.path).name
    if url.scheme != "https" or url.hostname != "cdn.donmai.us" or not re.fullmatch(r"[0-9a-f]{32}\.(jpg|png)", name):
        raise ValueError(f"Unexpected image URL at ID {row['id']}")
    return name


def image_path(directory, row):
    return directory / "images" / original_name(row)


def obtain(directory, row):
    path = image_path(directory, row)
    if path.is_symlink():
        return row["id"], path.name, "symlink"
    if path.is_file() and fingerprint(path, "md5") == path.stem:
        return None

    request = Request(row["file_url"], headers={"User-Agent": "S5000-Camie-validation/1.0"})
    temporary = path.with_suffix(path.suffix + f".{row['id']}.part")
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as source, temporary.open("wb") as stream:
                while chunk := source.read(1024**2):
                    stream.write(chunk)
            if fingerprint(temporary, "md5") != path.stem:
                return row["id"], path.name, "image MD5 differs"
            temporary.replace(path)
            return None
        except HTTPError as error:
            reason = f"HTTP {error.code}"
            if error.code not in (408, 429, 500, 502, 503, 504):
                break
        except (URLError, TimeoutError, http.client.HTTPException) as error:
            reason = type(error).__name__
        finally:
            temporary.unlink(missing_ok=True)
        if attempt < 2:
            time.sleep(2 ** (attempt + 1))
    return row["id"], path.name, reason


def fetch_images(directory, workers):
    manifest = directory / "val_dataset.csv"
    rows = load_manifest(manifest)
    images = directory / "images"
    images.mkdir(exist_ok=True)
    if images.is_symlink():
        raise ValueError("Image directory is a symlink")
    candidates = {original_name(row): row for row in rows}
    cache = {path.name for path in images.iterdir() if path.is_file() and not path.is_symlink()}
    pending = [row for name, row in candidates.items() if name not in cache]
    probe = [obtain(directory, row) for row in pending[:3]]
    cdn_blocked = len(probe) == 3 and all(item and item[2] in ("HTTP 401", "HTTP 403", "HTTP 429") for item in probe)
    missing = []
    if cdn_blocked:
        print("CDN access failed for the first 3 uncached originals. Verifying the local cache.", flush=True)
        for row in candidates.values():
            path = image_path(directory, row)
            if path.is_symlink() or not path.is_file() or fingerprint(path, "md5") != path.stem:
                missing.append((row["id"], path.name, "missing or invalid; CDN access failed"))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, issue in enumerate(pool.map(lambda row: obtain(directory, row), candidates.values()), 1):
                if issue:
                    missing.append(issue)
                if i % 500 == 0 or i == len(candidates):
                    print(f"Camie checked {i}/{len(candidates)} originals; unresolved {len(missing)}", flush=True)
    report = directory / "missing_images.csv"
    if missing:
        with report.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["danbooru_id", "filename", "error"])
            writer.writerows(missing)
        raise SystemExit(f"Camie dataset incomplete ({len(missing)} unresolved originals). See {report}.")
    report.unlink(missing_ok=True)
    print(f"Camie validation ready: {len(rows)} rows, {len(candidates)} MD5-verified originals.", flush=True)
