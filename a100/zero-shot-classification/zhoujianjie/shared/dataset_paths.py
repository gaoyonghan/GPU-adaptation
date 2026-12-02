"""Resolve shared dataset assets and their original source metadata."""
import os
from pathlib import Path

from .project_paths import LEGACY_DATASET_ROOT, PROJECT_ROOT

PROJECT_DATASET_ROOT = LEGACY_DATASET_ROOT
SHARED_DATASET_ROOT = Path(os.environ.get(
    "ZERO_SHOT_DATASET_ROOT", str(PROJECT_ROOT / "dataset")
)).expanduser()


def raw_dataset(relative):
    relative = Path(relative)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Expected a dataset-relative path, received {relative}")
    name = relative.parts[0]
    shared_name = "imagenet-1k" if name == "imagenet1k_validation" else name
    for directory in (SHARED_DATASET_ROOT / shared_name,
                      SHARED_DATASET_ROOT / "raw" / name,
                      PROJECT_DATASET_ROOT / "raw" / name):
        if directory.is_dir():
            return directory.joinpath(*relative.parts[1:])
    return (SHARED_DATASET_ROOT / shared_name).joinpath(*relative.parts[1:])


def dataset_metadata_root(directory):
    directory = Path(directory)
    if (directory / ".cache").is_dir():
        return directory
    if directory == raw_dataset("imagenet1k_validation"):
        return PROJECT_DATASET_ROOT / "raw/imagenet1k_validation"
    return directory
