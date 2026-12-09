"""Per-model paths without mutable module-level model state."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class ModelContext:
    MODEL_DIR: Path
    PROJECT_ROOT: Path
    DATASET_ROOT: Path
    WEIGHTS_PATH: Path
    RESULT_DIR: Path
    aliases: dict = field(default_factory=dict)
    legacy_byte_loader: bool = False

    @classmethod
    def from_model_dir(cls, model_dir, *, environment=None, output_root=None):
        model = Path(model_dir).resolve()
        project = model.parents[3]
        env = os.environ if environment is None else environment

        def configured(key, fallback):
            value = Path(env.get(key, fallback))
            return (value if value.is_absolute() else project / value).resolve()

        settings = json.loads((model / "inference/model.json").read_text())
        weights = model / "weights/best_model.pth"
        if env.get("CLASSIFICATION_WEIGHTS_ROOT"):
            weights = (
                configured("CLASSIFICATION_WEIGHTS_ROOT", ".")
                / model.name
                / "best_model.pth"
            )
        result = model / "result"
        if env.get("CLASSIFICATION_RESULT_ROOT"):
            result = configured("CLASSIFICATION_RESULT_ROOT", ".") / model.name
        if (
            result.is_relative_to(project / "classification")
            and result != model / "result"
        ):
            raise ValueError("Results cannot be written inside another model directory")
        if output_root is not None:
            output_root = Path(output_root)
            result = (output_root if output_root.is_absolute() else model / output_root).resolve()
            if not result.is_relative_to(model / "result") or result == model / "result":
                raise ValueError("Output root must be a new subdirectory of this model's result directory")
        return cls(
            model,
            project,
            configured("CLASSIFICATION_DATASET_ROOT", "dataset"),
            weights,
            result,
            settings.get("dataset_directory_aliases", {}),
            settings.get("legacy_byte_loader", False),
        )

    def project_path(self, value):
        value = Path(value)
        return (value if value.is_absolute() else self.PROJECT_ROOT / value).resolve()

    def dataset_relative_path(self, value):
        path = PurePosixPath(value)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError("Dataset member must be a contained relative path")
        return str(
            PurePosixPath(
                self.aliases.get(path.parts[0], path.parts[0]), *path.parts[1:]
            )
        )
