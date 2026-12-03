"""Prepare the complete AADB TestNew split and verify it at inference time."""

import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

MAT_SHA = "307e6b84666f3901ac7c56d3fc058859634517cc8f11acc0db8865ab22d4b567"
MAT_URL = "https://raw.githubusercontent.com/aimerykong/deepImageAestheticsAnalysis/master/AADBinfo.mat"
OFFICIAL_URL = ("https://drive.usercontent.google.com/download?"
                "id=115qnIQ-9pl5Vt06RyFue3b6DabakATmJ&export=download&confirm=t")
OFFICIAL_SIZE = 221891666
OFFICIAL_SHA = "7a8fc9c170d4312c1abceef440ce91b01c2f299cd47046868c91e398edf72ac8"
IMAGE_SET_SHA = "40e029577d93a1fc412c8954d0cdbc6e97465747c7c76b6d832e702d9198a61b"
ZIP_MEMBERS_SHA = "6dd018ccaa2e0ca32bf84e995f90be1a7a0680c712a4b88cb1244ebe7eafa61f"
MIRROR_URL = ("https://hf-mirror.com/datasets/Iceclear/AADB/resolve/"
              "45ac60de914a783545a0d956aadacbb5bfc36990/AADB.zip?download=true")
MIRROR_SIZE = 2562303457
IMAGES = "AADB_newtest_originalSize"
MANIFEST = "test_manifest.json"
THRESHOLD = 0.5


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def direct(path):
    if path.resolve() != path.absolute():
        raise ValueError(f"AADB path contains a symlink: {path}")
    return path


def official_annotations(path):
    from scipy.io import loadmat

    if sha256(direct(path)) != MAT_SHA:
        raise ValueError(f"Official AADB label SHA-256 differs: {path}")
    mat = loadmat(path, squeeze_me=True)
    pairs = zip(mat["testNameList"].tolist(), mat["testScore"].tolist(), strict=True)
    labels = {}
    for name, score in pairs:
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.(jpg|jpeg|png)", name, re.I)
                or name in labels or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("AADB test annotation has a duplicate name or invalid score")
        labels[name] = score
    if len(labels) != 1000:
        raise ValueError("Expected exactly 1,000 official AADB test annotations")
    return labels


def test_manifest(label_path):
    labels = official_annotations(label_path)
    root = label_path.parent
    path = direct(root / MANIFEST)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["annotation_sha256"] != MAT_SHA or manifest["split"] != "TestNew":
        raise ValueError("Invalid AADB test manifest")
    images = manifest["images"]
    if set(images) != set(labels):
        raise ValueError("AADB manifest does not match the official test split")
    verify_image_set(images)
    expected_dir = direct(root / IMAGES)
    if {p.name for p in expected_dir.iterdir()} != set(labels):
        raise ValueError("AADB image names differ from the complete TestNew membership")
    rows = []
    for name, score in labels.items():
        row = images[name]
        if row["score"] != score or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"AADB score or file hash missing or invalid: {name}")
        path = direct(expected_dir / name)
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append({"sample_id": name, "label": int(score >= THRESHOLD), "score": score,
                     "path": path, "image_sha256": row["sha256"]})
    return manifest, rows


def verify_image_set(images):
    evidence = "".join(f"{name},{row['sha256']}\n" for name, row in sorted(images.items()))
    if hashlib.sha256(evidence.encode()).hexdigest() != IMAGE_SET_SHA:
        raise ValueError("AADB file hashes differ from the official TestNew image set")


class RangeReader(io.RawIOBase):
    """Read only the requested entries in the pinned AADB ZIP."""

    def __init__(self):
        super().__init__()
        self.offset = 0
        self.block_start = -1
        self.block = b""
        self.block_size = 4 * 1024**2

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        target = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: MIRROR_SIZE}[whence] + offset
        if target < 0:
            raise OSError("Cannot seek before the beginning of the archive")
        self.offset = target
        return target

    def get_block(self, start):
        end = min(start + self.block_size, MIRROR_SIZE) - 1
        request = Request(f"{MIRROR_URL}&range_start={start}", headers={"Range": f"bytes={start}-{end}",
                                                                        "Accept-Encoding": "identity"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=35) as response:
                    expected = f"bytes {start}-{end}/{MIRROR_SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("AADB mirror did not honor the required byte range")
                    block = response.read()
                if len(block) != end - start + 1:
                    raise OSError("Truncated AADB mirror range")
                self.block = block
                self.block_start = start
                return
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    def read(self, size=-1):
        available = max(0, MIRROR_SIZE - self.offset)
        remaining = available if size < 0 else min(available, size)
        chunks = []
        while remaining:
            start = self.offset // self.block_size * self.block_size
            if start != self.block_start:
                self.get_block(start)
            within_block = self.offset - start
            take = min(remaining, len(self.block) - within_block)
            chunks.append(self.block[within_block:within_block + take])
            remaining -= take
            self.offset += take
        return b"".join(chunks)


def match_images(archive, labels):
    matches = {}
    for info in archive.infolist():
        member = PurePosixPath(info.filename)
        if info.is_dir() or member.name.startswith("._") or "__MACOSX" in member.parts:
            continue
        if IMAGES not in member.parts[:-1]:
            continue
        stripped = re.sub(r"^\d\.\d{3}_", "", member.name)
        if stripped not in labels:
            continue
        if stripped in matches:
            raise ValueError(f"Duplicate AADB test image {stripped}")
        matches[stripped] = info
    if set(matches) != set(labels):
        raise ValueError(f"AADB archive only matches {len(matches)} of the 1,000 test annotations")
    evidence = "".join(f"{name},{info.CRC},{info.file_size}\n" for name, info in sorted(matches.items()))
    if hashlib.sha256(evidence.encode()).hexdigest() != ZIP_MEMBERS_SHA:
        raise ValueError("AADB ZIP members differ from the official TestNew image set")
    return sorted(matches.items(), key=lambda item: item[1].header_offset)


def extract(root, archive, labels, provenance):
    matches = match_images(archive, labels)
    image_dir = direct(root / IMAGES)
    image_dir.mkdir(exist_ok=True)
    if any(p.name not in labels for p in image_dir.iterdir()):
        raise ValueError(f"Unexpected file in {image_dir}; review before proceeding")
    images = {}
    for index, (name, info) in enumerate(matches, 1):
        image = direct(image_dir / name)
        content = archive.read(info)
        digest = hashlib.sha256(content).hexdigest()
        if image.is_file():
            if sha256(image) != digest:
                raise ValueError(f"Existing AADB image differs from the archive: {image}")
        else:
            with image.open("xb") as stream:
                stream.write(content)
        images[name] = {"source_filename": PurePosixPath(info.filename).name, "score": labels[name], "sha256": digest}
        if index % 100 == 0:
            print(f"AADB TestNew {index}/1000", flush=True)
    verify_image_set(images)
    manifest = {"split": "TestNew", "annotation_sha256": MAT_SHA, "images": images, **provenance}
    temporary = direct(root / "test_manifest.json.part")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / MANIFEST)


def prepare_dataset(repo):
    from binary_setup import mirror_download
    from binary_specs import SDXL, SPECS

    cifake_spec = SPECS[SDXL]
    cifake = direct(repo / cifake_spec["path"])
    if not cifake.is_file() or sha256(cifake) != cifake_spec["data_hash"]:
        raise ValueError(f"CIFAKE shared test file missing or SHA-256 differs: {cifake}")
    print("CIFAKE | 20,000 test images | SHA-256 OK", flush=True)
    root = direct(repo / "dataset/AADB")
    root.mkdir(parents=True, exist_ok=True)
    label_path = direct(root / "AADBinfo.mat")
    if not label_path.exists():
        try:
            mirror_download(MAT_URL, label_path, MAT_SHA)
        except (subprocess.CalledProcessError, ValueError):
            with RangeReader() as reader, ZipFile(reader) as archive:
                content = archive.read("AADB/AADBinfo.mat")
            if hashlib.sha256(content).hexdigest() != MAT_SHA:
                raise ValueError("Mirror copy of the official AADB labels differs")
            with label_path.open("xb") as stream:
                stream.write(content)
    labels = official_annotations(label_path)
    if (root / MANIFEST).is_file():
        _, rows = test_manifest(label_path)
        if any(sha256(row["path"]) != row["image_sha256"] for row in rows):
            raise ValueError("An existing AADB test image differs from its recorded SHA-256")
        print("AADB TestNew | 1,000 test images | 已校验", flush=True)
        return
    partial = direct(root / ".official_aadb_test.zip.part")
    if not partial.exists() or partial.stat().st_size != OFFICIAL_SIZE:
        status = subprocess.run(["curl", "-fLSs", "--connect-timeout", "8", "--speed-time", "20",
                                 "--speed-limit", "1024", "--max-time", "1200", "--continue-at", "-",
                                 "-o", partial, OFFICIAL_URL]).returncode
        if status:
            print("官方测试包下载暂不可用，改用 hf-mirror 的 AADB 存档区段。", flush=True)
    if partial.is_file() and partial.stat().st_size == OFFICIAL_SIZE:
        if sha256(partial) != OFFICIAL_SHA:
            raise ValueError(f"Official AADB test archive SHA-256 differs: {partial}")
        with ZipFile(partial) as archive:
            extract(root, archive, labels, {"archive_url": OFFICIAL_URL, "archive_sha256": OFFICIAL_SHA})
    else:
        with RangeReader() as reader, ZipFile(reader) as archive:
            extract(root, archive, labels, {"archive_url": MIRROR_URL,
                                            "release": "Iceclear/AADB@45ac60de914a783545a0d956aadacbb5bfc36990",
                                            "verification": "Range responses, ZIP CRC and official image names"})
    partial.unlink(missing_ok=True)
    print("AADB TestNew | 1,000 test images and official scores | OK", flush=True)
