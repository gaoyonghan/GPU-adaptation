#!/usr/bin/env python3
"""Safely restore the task venv archive into /opt/venvs; do not activate a shell."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile


TASKS = {
    "classification": ("classification-eval", "classification-eval.tar.gz"),
    "mask-generation": ("mask-eval", "mask-eval.tar.gz"),
}


def validate_archive(archive: tarfile.TarFile, root_name: str):
    members = archive.getmembers()
    if not members:
        raise ValueError("Environment archive is empty")
    for member in members:
        path = PurePosixPath(member.name)
        if path.is_absolute() or not path.parts or path.parts[0] != root_name:
            raise ValueError(f"Unexpected archive path: {member.name}")
        if ".." in path.parts:
            raise ValueError(f"Unsafe archive path: {member.name}")
        if member.issym():
            link = PurePosixPath(member.linkname)
            target = PurePosixPath(os.path.normpath(str(path.parent / link)))
            if link.is_absolute() or target.parts[0] != root_name or ".." in target.parts:
                raise ValueError(f"Unsafe symlink in archive: {member.name}")
        elif member.islnk():
            link = PurePosixPath(member.linkname)
            if link.is_absolute() or not link.parts or link.parts[0] != root_name or ".." in link.parts:
                raise ValueError(f"Unsafe hard link in archive: {member.name}")
        elif not (member.isfile() or member.isdir()):
            raise ValueError(f"Unsupported archive member: {member.name}")
    return members


def restore(archive_path: Path, target: Path, env_name: str) -> None:
    if target.exists():
        if not (target / "bin/python").is_file():
            raise RuntimeError(f"Environment path exists but is incomplete: {target}")
        print(f"Environment already exists; not overwriting it: {target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{env_name}.restore-{os.getpid()}"
    if staging.exists():
        raise FileExistsError(f"Restore staging path already exists: {staging}")
    staging.mkdir()
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            members = validate_archive(archive, env_name)
            archive.extractall(staging, members=members)
        restored = staging / env_name
        if not (restored / "bin/python").is_file():
            raise RuntimeError("Archive did not contain the expected Python environment")
        restored.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Environment restored to: {target}")


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] != "venv":
        print(f"Usage: {Path(sys.argv[0]).name} venv", file=sys.stderr)
        return 2
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("Run this script with Python 3.10, e.g. /usr/bin/python3.10")

    environment_dir = Path(__file__).resolve().parent
    task_dir = environment_dir.parent.parent
    env_name, archive_name = TASKS[task_dir.name]
    archive_path = environment_dir / archive_name
    if not archive_path.is_file():
        raise FileNotFoundError(f"Environment archive missing in {environment_dir}")

    restore(
        archive_path,
        Path("/opt/venvs") / env_name,
        env_name,
    )
    print("Restore finished. This script does not activate the environment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
