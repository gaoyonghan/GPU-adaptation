"""Download pinned public artifacts and verify SHA256 or Git blob identity."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import math
from pathlib import Path
import re
import shutil
import subprocess


def identity(path, metadata):
    if not path.is_file() or path.stat().st_size != metadata["size"]:
        return False
    if metadata.get("lfs"):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest() == metadata["lfs"]["sha256"]
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == metadata["blobId"]


def fetch_asset(url, target, metadata):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if identity(target, metadata):
        print("Verified existing asset:", target.name, flush=True)
        return
    if target.exists():
        raise RuntimeError("Existing file has unexpected contents: " + str(target))
    incoming = target.with_name("." + target.name + ".incoming")
    if metadata["size"] < 1024 * 1024 or not metadata.get("lfs"):
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--connect-timeout", "8", "--max-time", "45", "--retry", "2",
                        "--output", str(incoming), url], check=True)
    else:
        total, chunk = metadata["size"], 8 * 1024 * 1024
        cache = target.parent / (".ranges-" + target.name)
        cache.mkdir(exist_ok=True)
        count = math.ceil(total / chunk)

        def fetch_part(index):
            start, end = index * chunk, min((index + 1) * chunk, total) - 1
            part, header = cache / ("part-%03d" % index), cache / ("part-%03d.headers" % index)
            expected = "bytes %d-%d/%d" % (start, end, total)

            def complete():
                if not part.exists() or part.stat().st_size != end - start + 1 or not header.exists():
                    return False
                ranges = re.findall(r"^content-range:\s*(.*?)\s*$", header.read_text(errors="replace"), re.I | re.M)
                return bool(ranges) and ranges[-1].strip() == expected

            if not complete():
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                "--connect-timeout", "8", "--max-time", "90", "--retry", "2",
                                "--retry-delay", "1", "--range", "%d-%d" % (start, end),
                                "--dump-header", str(header), "--output", str(part), url], check=True)
            if not complete():
                raise RuntimeError("Invalid download byte range: " + str(index))
            return part

        parts = {}
        print("Downloading {}: {:.1f} MiB".format(target.name, total / 1024 ** 2), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {pool.submit(fetch_part, index): index for index in range(count)}
            for future in as_completed(pending):
                parts[pending[future]] = future.result()
                print("{}: {}/{} ranges".format(target.name, len(parts), count), flush=True)
        with incoming.open("wb") as output:
            for index in range(count):
                with parts[index].open("rb") as stream:
                    shutil.copyfileobj(stream, output)
    if not identity(incoming, metadata):
        raise RuntimeError("Artifact does not match the pinned repository hash: " + target.name)
    incoming.replace(target)
    if metadata["size"] >= 1024 * 1024 and metadata.get("lfs") and cache.resolve().parent == target.parent.resolve():
        shutil.rmtree(cache)
    print("Verified:", target.name, flush=True)
