"""定位已整理的数据集及其评测样本清单。"""

from pathlib import Path


def dataset_paths(root, name):
    """查找直接包含样本清单的目录或同名子目录，返回资源与清单的根目录。"""
    root = Path(root).expanduser().resolve()
    for candidate in (root, root / name):
        if (candidate / "evaluation_samples.jsonl").is_file():
            return candidate, candidate
    raise FileNotFoundError(
        f"Missing evaluation_samples.jsonl for {name} under {root}. "
        "Set data.root or pass --dataset-root with a prepared dataset."
    )
