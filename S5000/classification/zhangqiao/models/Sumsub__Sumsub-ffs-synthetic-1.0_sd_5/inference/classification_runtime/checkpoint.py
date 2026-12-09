import hashlib
import importlib
import importlib.util
import sys
import tempfile
import uuid
from pathlib import Path, PurePosixPath


def _virtual_path(root, name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"Invalid bundle member: {name!r}")
    relative = PurePosixPath(name)
    if relative.is_absolute() or any(
        (part in ("", ".", "..") for part in name.split("/"))
    ):
        raise ValueError(f"Unsafe bundle member: {name!r}")
    return root.joinpath(*relative.parts)


class RuntimeBundle:
    """Safely materialize a portable checkpoint for one inference lifetime."""

    def __init__(
        self,
        paths,
        model_spec,
        sources,
        checkpoint=None,
        loader=None,
        require_data=True,
    ):
        self.require_data = require_data
        self.loader = loader
        self.paths = paths
        self.model_spec = model_spec
        self.sources = sources
        self.checkpoint = (
            self.paths.project_path(checkpoint)
            if checkpoint is not None
            else self.paths.WEIGHTS_PATH
        )
        self.spec = dict(self.model_spec)
        self.metadata = self.spec
        self.root = self.model_dir = None
        self._temporary = None
        self._paths = []
        self._loaded_modules = set()
        self.files = ()
        self.sha256 = {}
        self.model_key = self.spec.get("model_key")

    def __enter__(self):
        if self._temporary is not None:
            return self
        self._temporary = tempfile.TemporaryDirectory(prefix="classification-runtime-")
        self.root = Path(self._temporary.name)
        try:
            import torch

            archive = (
                self.loader(self.checkpoint)
                if self.loader
                else torch.load(
                    self.checkpoint, map_location="cpu", weights_only=True, mmap=True
                )
            )
            if (
                not isinstance(archive, dict)
                or archive.get("format") != "classification-bundle-v1"
            ):
                raise ValueError("Expected a classification-bundle-v1 checkpoint")
            key = archive.get("model_key")
            if not isinstance(key, str) or len(PurePosixPath(key).parts) != 1:
                raise ValueError("Invalid checkpoint model_key")
            if self.model_key and self.model_key != key:
                raise ValueError(
                    f"Checkpoint belongs to {key}, expected {self.model_key}"
                )
            metadata = archive.get("metadata", {})
            files = archive.get("files")
            hashes = archive.get("sha256")
            if (
                not isinstance(metadata, dict)
                or not isinstance(files, dict)
                or (not isinstance(hashes, dict))
            ):
                raise ValueError(
                    "Checkpoint requires metadata, files, and sha256 dictionaries"
                )
            self.spec = {**metadata, **self.spec, "model_key": key}
            self.metadata = self.spec
            self.model_key = key
            self.model_dir = _virtual_path(self.root, key)
            if not isinstance(self.spec.get("backend"), str):
                raise ValueError("Missing model backend")
            if set(files) != set(hashes):
                raise ValueError(
                    "The asset hash manifest must cover every checkpoint file"
                )
            self.files = tuple(files)
            self.sha256 = dict(hashes)
            for name, payload in files.items():
                path = _virtual_path(self.root, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(payload, bytes):
                    path.write_bytes(payload)
                elif (
                    isinstance(payload, torch.Tensor)
                    and payload.dtype == torch.uint8
                    and (payload.ndim == 1)
                ):
                    payload.numpy().tofile(path)
                elif isinstance(payload, (list, tuple)):
                    with path.open("wb") as handle:
                        for index, chunk in enumerate(payload):
                            if (
                                not isinstance(chunk, torch.Tensor)
                                or chunk.dtype != torch.uint8
                                or chunk.ndim != 1
                            ):
                                raise ValueError(
                                    f"Invalid uint8 chunk {index} in bundle asset: {name}"
                                )
                            if not chunk.is_contiguous():
                                raise ValueError(
                                    f"Noncontiguous chunk {index} in bundle asset: {name}"
                                )
                            chunk.numpy().tofile(handle)
                else:
                    raise ValueError(
                        f"Bundle asset is not raw bytes, uint8 storage, or uint8 chunks: {name}"
                    )
            del archive, files
            for name, source in self.sources.items():
                path = _virtual_path(self.root, name)
                if path.exists():
                    raise ValueError(f"Source collides with checkpoint asset: {name}")
                if not isinstance(source, str):
                    raise ValueError(f"Embedded source is not text: {name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")
            self.dataset_paths = {}
            for virtual, relative in (
                self.spec.get("dataset_links", {}) if self.require_data else {}
            ).items():
                if not isinstance(relative, str) or not relative.startswith(
                    "../../Dataset/"
                ):
                    raise ValueError(
                        f"Unexpected packaged dataset reference: {relative!r}"
                    )
                tail = relative[len("../../Dataset/") :]
                tail = self.paths.dataset_relative_path(tail)
                target = _virtual_path(self.paths.DATASET_ROOT, tail).resolve(
                    strict=True
                )
                if not target.is_relative_to(self.paths.DATASET_ROOT):
                    raise ValueError("Dataset reference escapes shared dataset")
                self.dataset_paths[virtual] = target
            if not self.model_dir.is_dir():
                raise ValueError("Checkpoint does not contain its model directory")
            return self
        except BaseException:
            self.close()
            raise

    def add_import_path(self, relative):
        source = _virtual_path(self.root, relative)
        if not source.is_dir():
            raise FileNotFoundError(f"Missing bundled architecture sources: {relative}")
        names = {p.stem for p in source.glob("*.py") if p.stem != "__init__"}
        names.update(
            (
                p.name
                for p in source.iterdir()
                if p.is_dir() and (p / "__init__.py").is_file()
            )
        )
        for name in names:
            existing = sys.modules.get(name)
            location = getattr(existing, "__file__", "") if existing else ""
            if existing is not None and (not str(location).startswith(str(source))):
                raise RuntimeError(
                    f"Native package {name!r} is already loaded from another location; use a separate worker for this backend"
                )
        value = str(source)
        if value not in sys.path:
            sys.path.insert(0, value)
            self._paths.append(value)
        importlib.invalidate_caches()
        return source

    def import_source(self, relative):
        path = _virtual_path(self.root, relative)
        name = "_classification_source_" + uuid.uuid4().hex
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import bundled source: {relative}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        self._loaded_modules.add(name)
        spec.loader.exec_module(module)
        return module

    def resolve_data(self, value):
        parts = PurePosixPath(value)
        if parts.is_absolute() or ".." in parts.parts:
            raise ValueError("Unsafe virtual dataset path")
        for prefix, target in sorted(
            self.dataset_paths.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if value == prefix:
                return target
            if value.startswith(prefix + "/"):
                resolved = target.joinpath(
                    *PurePosixPath(value[len(prefix) + 1 :]).parts
                ).resolve(strict=True)
                if target.is_dir() and (not resolved.is_relative_to(target)):
                    raise ValueError("Dataset member escapes its root")
                return resolved
        raise FileNotFoundError(f"Unknown packaged dataset reference: {value}")

    def verify(self):
        if self.root is None or self._temporary is None:
            raise RuntimeError("Enter RuntimeBundle before verification")
        for name, expected in self.sha256.items():
            digest = hashlib.sha256()
            with _virtual_path(self.root, name).open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Checkpoint asset SHA256 mismatch: {name}")
        for name, target in self.dataset_paths.items():
            if not target.exists():
                raise FileNotFoundError(target)
        return {
            "model_key": self.model_key,
            "backend": self.spec["backend"],
            "asset_files": len(self.files),
            "source_files": len(self.sources),
            "dataset_links": len(self.spec.get("dataset_links", {})),
            "sha256_verified": True,
        }

    def close(self):
        for value in self._paths:
            if value in sys.path:
                sys.path.remove(value)
        self._paths.clear()
        for name in self._loaded_modules:
            sys.modules.pop(name, None)
        self._loaded_modules.clear()
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
