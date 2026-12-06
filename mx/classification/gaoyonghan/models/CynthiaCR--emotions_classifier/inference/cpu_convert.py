import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf
from PIL import Image
from tf_keras import layers
from transformers import AutoImageProcessor

tf.config.set_visible_devices([], "GPU")
source, target, data_dir, manifest_path, run_dir = map(Path, sys.argv[1:])
image_processor = AutoImageProcessor.from_pretrained(source, local_files_only=True)
height = image_processor.size["height"]
width = image_processor.size["width"]
if (height, width) != (224, 224):
    raise ValueError(f"Unexpected Cynthia ViT input size: {(height, width)}")

validation_transforms = [
    layers.CenterCrop(height, width),
    layers.Rescaling(scale=1.0 / 127.5, offset=-1),
]
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
selected = [row for row in manifest["samples"] if row["partition"] == "evaluation"]
if "smoke_sample_ids" in manifest:
    selected = [row for row in selected if row["sample_id"] in manifest["smoke_sample_ids"]]
print(f"Keras CPU preprocessing: {len(selected)} images")
start = time.perf_counter()
pixels = np.empty((len(selected), 3, width, height), dtype=np.float32)
for index, row in enumerate(selected):
    path = data_dir / row["sample_id"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Image changed after split creation: {path}")
    with Image.open(path) as image:
        tensor = tf.expand_dims(tf.convert_to_tensor(np.array(image.convert("RGB"))), 0)
    for transform in validation_transforms:
        tensor = transform(tensor)
    pixels[index] = tf.transpose(tf.squeeze(tensor)).numpy()
np.save(run_dir / "pixel_values.npy", pixels, allow_pickle=False)
preprocess_seconds = time.perf_counter() - start


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


source_hashes = {name: digest(source / name) for name in
                 ("tf_model.h5", "config.json", "preprocessor_config.json")}
report_name = "conversion.json"
if target.exists():
    report = json.loads((target / report_name).read_text(encoding="utf-8"))
    if (report["source_sha256"] != source_hashes
            or report["converted_sha256"] != digest(target / "model.safetensors")):
        raise ValueError(f"Converted model provenance mismatch. Select a new PT_MODEL_DIR: {target}")
else:
    import torch
    from transformers import AutoModelForImageClassification, TFAutoModelForImageClassification

    print("Converting the TensorFlow checkpoint on CPU and checking logits.")
    tf_model = TFAutoModelForImageClassification.from_pretrained(source, local_files_only=True)
    pt_model = AutoModelForImageClassification.from_pretrained(
        source, from_tf=True, local_files_only=True,
    ).cpu().eval()
    indices = [0, len(selected) // 2, len(selected) - 1]
    reference = tf_model(pixel_values=tf.convert_to_tensor(pixels[indices]), training=False).logits.numpy()
    with torch.inference_mode():
        converted = pt_model(pixel_values=torch.from_numpy(pixels[indices])).logits.numpy()
    if not np.isfinite(reference).all() or not np.isfinite(converted).all():
        raise ValueError("Conversion check produced non-finite logits.")
    np.testing.assert_allclose(converted, reference, rtol=2e-4, atol=2e-4)
    np.testing.assert_array_equal(converted.argmax(axis=1), reference.argmax(axis=1))

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cy-conversion-", dir=target.parent) as temp:
        staging = Path(temp) / "model"
        pt_model.save_pretrained(staging, safe_serialization=True)
        report = {
            "source_sha256": source_hashes,
            "converted_sha256": digest(staging / "model.safetensors"),
            "checked_sample_ids": [selected[index]["sample_id"] for index in indices],
            "max_abs_logit_diff": float(np.max(np.abs(converted - reference))),
            "atol": 2e-4,
            "rtol": 2e-4,
            "tensorflow_version": tf.__version__,
            "torch_version": str(torch.__version__),
        }
        (staging / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        staging.rename(target)

(run_dir / "preprocessing.json").write_text(
    json.dumps({"cpu_preprocess_seconds": preprocess_seconds, "samples": len(selected),
                "tensorflow_version": tf.__version__}, indent=2),
    encoding="utf-8",
)
