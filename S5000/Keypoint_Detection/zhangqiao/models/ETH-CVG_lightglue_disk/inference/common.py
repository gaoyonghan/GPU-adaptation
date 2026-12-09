import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

EXCLUDED = ["i_contruction", "i_crownnight", "i_dc", "i_pencils",
            "i_whitebuilding", "v_artisans", "v_astronautis", "v_talent"]
SCHEMA = "hpatches-matching-v1"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4*1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()

def manifest(root, all_sequences=False, limit=0):
    root = Path(root)
    folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(("i_", "v_")))
    if not all_sequences:
        folders = [p for p in folders if p.name not in EXCLUDED]
    if not folders:
        raise ValueError(f"No HPatches sequences under {root}")
    pairs = []
    image_cache = {}
    for folder in folders:
        for j in range(2,7):
            imgs = []
            for k in (1,j):
                rel = str((folder / f"{k}.ppm").relative_to(root))
                if rel not in image_cache:
                    with Image.open(root/rel) as im:
                        wh = list(im.size)
                    image_cache[rel] = {"path":rel, "size":wh, "sha256":sha256(root/rel)}
                imgs.append(image_cache[rel])
            hfile = folder / f"H_1_{j}"
            H = np.loadtxt(hfile).reshape(3,3)
            if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
                raise ValueError(f"Invalid homography: {hfile}")
            pairs.append({"pair_id":f"{folder.name}/1-{j}", "sequence":folder.name,
                          "group":"illumination" if folder.name.startswith("i_") else "viewpoint",
                          "image0":imgs[0], "image1":imgs[1], "H_0to1":H.tolist(),
                          "homography_sha256":sha256(hfile)})
            if limit and len(pairs) == limit:
                return pairs
    expected = 580 if all_sequences else 540
    if len(pairs) != expected:
        raise ValueError(f"Expected {expected} pairs, found {len(pairs)}; incomplete/different HPatches dataset")
    return pairs
