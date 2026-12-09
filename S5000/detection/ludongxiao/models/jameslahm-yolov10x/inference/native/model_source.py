"""Load the verified bundled YOLOv10 fork for this model."""
from pathlib import Path
import sys

from portable_source_revision import verified_source_revision


MODEL = Path(__file__).resolve().parents[2]
SOURCE_ROOT = MODEL / "resources/runtime/assets/workspace/official_sources/object_detection"
REVISION = "453c6e38a51e9d1d5a2aa5fb7f1014a711913397"


def load(source=SOURCE_ROOT):
    root = source / "yolov10"
    verified_source_revision(root, expected=REVISION)
    sys.path.insert(0, str(root))
    import ultralytics

    if ultralytics.__version__ != "8.1.34" or not Path(ultralytics.__file__).is_relative_to(root):
        raise RuntimeError("Unexpected YOLOv10 framework")
    return ultralytics
