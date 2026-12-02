"""Scope native source imports to one model worker."""

import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def native_source_path(root, package=None):
    root = Path(root).resolve()
    if package:
        for name, module in tuple(sys.modules.items()):
            if name == package or name.startswith(package + "."):
                origin = getattr(module, "__file__", None)
                if not origin or not Path(origin).resolve().is_relative_to(root):
                    raise RuntimeError(
                        f"{package} is loaded from another model; use a separate worker"
                    )
    previous = list(sys.path)
    existing_modules = set(sys.modules)
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path[:] = previous
        # Release only modules imported by this scope from its native source.
        # Framework packages and modules belonging to an outer session stay loaded.
        for name in set(sys.modules) - existing_modules:
            origin = getattr(sys.modules[name], "__file__", None)
            if origin and Path(origin).resolve().is_relative_to(root):
                del sys.modules[name]
