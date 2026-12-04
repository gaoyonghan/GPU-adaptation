"""Project-relative paths and explicitly configured read-only asset locations."""
import json
import os
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[2]
CONTRIBUTOR = TASK_ROOT / "zhoujianjie"
PROJECT_ROOT = TASK_ROOT.parent
_configuration = json.loads((CONTRIBUTOR / "runtime_paths.json").read_text())
EXTERNAL_ROOT = (CONTRIBUTOR / Path(os.environ.get("ZERO_SHOT_ASSET_ROOT", _configuration["external_asset_root"])).expanduser()).resolve()
LEGACY_DATASET_ROOT = (CONTRIBUTOR / Path(os.environ.get(
    "ZERO_SHOT_LEGACY_DATASET_ROOT", _configuration["legacy_dataset_root"]
)).expanduser()).resolve()


def legacy_path(relative):
    relative = Path(relative)
    parts = relative.parts
    if parts and parts[0] == "model_inference_for_GPU_adaptation":
        parts = parts[1:]
        if parts and parts[0] == "zero-shot-classification":
            return TASK_ROOT.joinpath(*parts[1:])
        if parts and parts[0] == "dataset":
            return LEGACY_DATASET_ROOT.joinpath(*parts[1:])
        return PROJECT_ROOT.joinpath(*parts)
    return EXTERNAL_ROOT / relative


def standard_dataset_path(relative):
    relative = Path(relative)
    if relative.is_absolute():
        return relative
    candidate = PROJECT_ROOT / relative
    if candidate.is_dir():
        return candidate
    parts = relative.parts
    if parts and parts[0] == "dataset":
        return LEGACY_DATASET_ROOT.joinpath(*parts[1:])
    return candidate


def display_path(path):
    path = Path(path)
    if path.is_relative_to(PROJECT_ROOT):
        return str(path.relative_to(PROJECT_ROOT))
    return str(path)
