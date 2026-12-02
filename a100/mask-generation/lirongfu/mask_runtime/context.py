"""Model paths and the single resolved execution configuration."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from .batching import batching_description
from .files import digest
from .sources import read_sources


def environment_identity(device):
    """Fingerprint installed execution dependencies without importing them."""
    packages = {}
    for name in (
        "torch",
        "torchvision",
        "transformers",
        "numpy",
        "peft",
        "refiners",
        "onnxruntime",
        "onnxruntime-gpu",
        "pycocotools",
        "hydra-core",
        "triton",
        "safetensors",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    identity = {"python": sys.version, "packages": packages, "device": device}
    node = os.environ.get("MASK_NODE_BINARY") or shutil.which("node")
    if node:
        identity["node"] = subprocess.check_output(
            [node, "--version"], text=True, timeout=60
        ).strip()
    else:
        identity["node"] = None
    # Runtime already imports torch before requesting this identity. Avoid
    # initializing a framework merely for a code or dataset preflight.
    torch = sys.modules.get("torch")
    if torch is not None:
        identity["torch_loaded"] = str(torch.__version__)
        identity["cuda_runtime"] = torch.version.cuda
        identity["cudnn"] = torch.backends.cudnn.version()
        if device.startswith("cuda") and torch.cuda.is_available():
            index = (
                int(device.split(":", 1)[1])
                if ":" in device
                else torch.cuda.current_device()
            )
            props = torch.cuda.get_device_properties(index)
            identity["gpu"] = {
                "index": index,
                "name": props.name,
                "compute_capability": [props.major, props.minor],
                "total_memory": props.total_memory,
                "uuid": str(getattr(props, "uuid", "unavailable")),
            }
    return identity


class ModelPaths:
    def __init__(self, model_dir):
        self.MODEL_DIR = Path(model_dir).resolve()
        self.PROJECT_ROOT = self.MODEL_DIR.parents[3]
        self.DATASET_ROOT = self.project_path(
            os.environ.get("MASK_DATASET_ROOT", "dataset")
        )
        self.RESULT_DIR = (
            self.project_path(os.environ["MASK_RESULT_ROOT"]) / self.MODEL_DIR.name
            if os.environ.get("MASK_RESULT_ROOT")
            else self.MODEL_DIR / "result"
        )
        self.WEIGHTS_PATH = (
            self.project_path(os.environ["MASK_WEIGHTS_ROOT"])
            / self.MODEL_DIR.name
            / "best_model.pth"
            if os.environ.get("MASK_WEIGHTS_ROOT")
            else self.MODEL_DIR / "weights/best_model.pth"
        )
        self.EVALUATOR = self.PROJECT_ROOT / "mask-generation/evaluate.py"

    def project_path(self, value):
        path = Path(value)
        return (path if path.is_absolute() else self.PROJECT_ROOT / path).resolve()

    def resolve_legacy_dataset(self, relative):
        prefix = "../../Dataset/"
        if not isinstance(relative, str) or not relative.startswith(prefix):
            raise ValueError("Unexpected checkpoint dataset reference")
        target = (self.DATASET_ROOT / relative[len(prefix) :]).resolve(strict=True)
        if not target.is_relative_to(self.DATASET_ROOT):
            raise ValueError("Dataset reference escapes shared root")
        return target


class ModelContext:
    def __init__(self, model_dir):
        self.paths = ModelPaths(model_dir)
        self.model_dir = self.paths.MODEL_DIR
        self.owner_dir = self.model_dir.parents[1]
        self.runtime_dir = self.owner_dir / "mask_runtime"
        self.spec = json.loads((self.model_dir / "inference/config.json").read_text())
        if self.spec["key"] != self.model_dir.name:
            raise ValueError("Configuration belongs to another model")
        self.sources = read_sources(self.model_dir, self.owner_dir)

    @property
    def node_source(self):
        return (self.runtime_dir / "inference.mjs").read_text()

    @property
    def timing_source(self):
        return (self.runtime_dir / "forward_native.py").read_text()

    def code_identity(self):
        """Hash actual dependency content, including referenced native files."""
        files = {}
        for base in (self.runtime_dir, self.model_dir / "inference"):
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.suffix in (".py", ".json", ".mjs", ".js"):
                    files[str(path.relative_to(self.owner_dir))] = digest(path)
        manifest = json.loads((self.model_dir / "inference/sources.json").read_text())
        for virtual, relative in sorted(manifest.items()):
            files["native:" + virtual] = digest(self.owner_dir / relative)
        return files

    def data_identity(self):
        """Track dataset identity without hashing every image on each startup.

        Hash annotations and fixed manifests, not every input image. A new
        data_revision is required if image pixels are changed while the same
        annotation files are retained. Directory mtimes are never used.
        """
        root = self.paths.DATASET_ROOT / self.spec["dataset"]
        if not root.is_dir():
            raise FileNotFoundError(root)
        rows = {}
        for pattern in self.spec["data_identity_files"]:
            files = sorted(root.glob(pattern))
            if not files:
                raise FileNotFoundError(
                    f"Missing dataset identity files: {root}/{pattern}"
                )
            for path in files:
                if path.is_file():
                    rows[str(path.relative_to(root))] = digest(path)
        return {
            "root": str(root.resolve()),
            "revision": self.spec["data_revision"],
            "inventory_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        }

    def execution_identity(self, args, weight_identity, *, require_data=True):
        value = {
            "model": self.spec["key"],
            "config": self.spec,
            "weights": weight_identity,
            "code": self.code_identity(),
            "data": self.data_identity() if require_data else None,
            "device": args.device,
            "environment": environment_identity(args.device),
            "batching": batching_description(self.spec, args),
            "sample_limit": args.max_samples,
            "mode": "check" if args.check else "inference",
            "require_data": require_data,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[
            :24
        ]
