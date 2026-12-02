from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .files import atomic_json, digest, relative_member
from .journal import ForwardJournal
from .timing import ForwardTiming


class Runtime:
    def __init__(self, args, context, *, require_data=True):
        self.context = context
        self.require_data = require_data
        self.args = args
        import torch

        with torch.serialization.safe_globals([bytes]):
            package = torch.load(
                self.context.paths.WEIGHTS_PATH,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        weight_identity = hashlib.sha256(
            json.dumps(package["sha256"], sort_keys=True).encode()
        ).hexdigest()
        del package
        signature = context.execution_identity(
            args, weight_identity, require_data=require_data
        )
        self.work = (
            args.work_dir
            or Path(tempfile.gettempdir())
            / f"mask-unified-{self.context.spec['key']}-{signature}"
        ).resolve()
        project = self.context.paths.PROJECT_ROOT
        if self.work == project or self.work.is_relative_to(project):
            raise ValueError("Work directory must be outside the Model/Dataset project")
        self.marker = self.work / ".mask-work.json"
        identity = {"model": self.context.spec["key"], "signature": signature}
        if self.work.exists() and any(self.work.iterdir()):
            if (
                not self.marker.is_file()
                or json.loads(self.marker.read_text()) != identity
            ):
                raise ValueError(
                    "Work directory belongs to another run; choose a separate --work-dir"
                )
        self.work.mkdir(parents=True, exist_ok=True)
        atomic_json(self.marker, identity)
        self.root = self.work / "runtime"
        self.root.mkdir(exist_ok=True)
        self.model = self.root / self.context.spec["key"]
        self.cache = self.work / "cache"
        self.cache.mkdir(exist_ok=True)
        self.result = self.work / "predictions"
        self.result.mkdir(exist_ok=True)
        self.forward_timing = ForwardTiming(args.device)
        self.forward_journal = ForwardJournal(
            self.work / "forward_time.json", self.context, self.args
        )
        self.expected_timing_count = None
        self.timing_complete = True

    def unpack(self):
        import torch

        with torch.serialization.safe_globals([bytes]):
            package = torch.load(
                self.context.paths.WEIGHTS_PATH,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        if (
            package.get("format") != "mask-bundle-v1"
            or package.get("model_key") != self.context.spec["key"]
        ):
            raise ValueError("Wrong model checkpoint bundle")
        self.metadata = package["metadata"]
        if set(package["files"]) != set(package["sha256"]):
            raise ValueError("Incomplete asset hash manifest")
        for name, payload in package["files"].items():
            path = relative_member(self.root, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            expected = package["sha256"][name]
            if path.is_file() and digest(path) == expected:
                continue
            with path.open("wb") as stream:
                if isinstance(payload, bytes):
                    stream.write(payload)
                else:
                    for chunk in (
                        payload if isinstance(payload, (list, tuple)) else [payload]
                    ):
                        if (
                            not isinstance(chunk, torch.Tensor)
                            or chunk.dtype != torch.uint8
                            or chunk.ndim != 1
                        ):
                            raise ValueError(f"Invalid asset payload: {name}")
                        chunk.numpy().tofile(stream)
            if digest(path) != expected:
                raise ValueError(f"Weight/config hash mismatch: {name}")
            path.chmod(package.get("modes", {}).get(name, 420))
        for name, source in self.context.sources.items():
            path = relative_member(self.root, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                source.replace("__MASK_ROOT__", str(self.root)), encoding="utf-8"
            )
        for name, target in self.metadata.get("links", {}).items():
            path = relative_member(self.root, name)
            destination = relative_member(self.root, target)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_symlink():
                path.symlink_to(
                    os.path.relpath(destination, path.parent), target_is_directory=True
                )
        self.data = {}
        for name, relative in (
            self.metadata["datasets"] if self.require_data else {}
        ).items():
            if Path(relative).is_absolute():
                raise ValueError("Dataset paths must be relative")
            target = self.context.paths.resolve_legacy_dataset(relative)
            self.data[name] = target
            link = self.root / "_shared_test_resources/data" / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() and link.resolve() != target:
                link.unlink()
            if not link.is_symlink():
                link.symlink_to(target, target_is_directory=True)
        del package
        # Timing adapters are checked-in source files selected by sources.json.
        # No runtime source rewriting, decorators or string substitutions.
        (self.root / "_forward_native.py").write_text(self.context.timing_source)
        return self

    def python(self, relative, arguments, repo=None, cwd=None):
        return self.python_absolute(self.root / relative, arguments, repo=repo, cwd=cwd)

    def python_absolute(self, script, arguments, repo=None, cwd=None):
        environment = dict(os.environ)
        environment["FORWARD_JOURNAL"] = str(self.forward_journal.path)
        environment["MASK_RUN_ID"] = self.args.run_id
        environment["MASK_SAMPLE_LIMIT"] = str(self.args.max_samples)
        if hasattr(self, "forward_unit"):
            environment["FORWARD_UNIT"] = self.forward_unit
        paths = [str(self.root)]
        paths.append(str(self.context.owner_dir))
        if repo:
            paths.append(str(self.root / "_shared_test_resources/code" / repo))
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        command = [sys.executable, "-B", str(script), *map(str, arguments)]
        return self.run_command(command, cwd=cwd or self.model, env=environment)

    def run_command(self, command, *, cwd=None, env=None):
        """Route native diagnostics through the caller's log or service stream."""
        with subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as child:
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                code = child.wait()
            except BaseException:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                raise
        if code:
            raise subprocess.CalledProcessError(code, command)

    def cleanup(self):
        if self.args.keep_work:
            print(f"Work retained: {self.work}")
        elif self.marker.is_file() and self.work.name not in ("", ".", ".."):
            shutil.rmtree(self.work)
