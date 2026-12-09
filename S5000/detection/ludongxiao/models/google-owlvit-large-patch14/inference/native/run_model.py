"""OWL-ViT L/14 on S5000 with the Scenic validation protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

MODEL_ROOT = Path(__file__).resolve().parents[2]
PROMPTS = (
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
)
SIZE = 840
CLIP_MEAN = (0.48145466, 0.45782750, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(directory, name, value):
    path = directory / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def load_inputs(data_root, phase, tf, tfds, image_start, image_stop):
    builder = tfds.builder_from_directory(str(data_root / "tfds/lvis/1.3.0"))
    split = "validation[:10]" if phase == "smoke" else "validation"
    expected = 10 if phase == "smoke" else 19809
    if image_stop is not None:
        split = f"validation[{image_start}:{image_stop}]"
        expected = image_stop - image_start
    if builder.info.splits["validation"].num_examples != 19809:
        raise ValueError("Unexpected LVIS TFDS validation size")
    names = builder.info.features["objects"]["label"].names
    if len(names) != 1203:
        raise ValueError("Unexpected LVIS TFDS class list")

    def resize(example):
        pixels = tf.cast(example["image"], tf.float32) / 255.0
        original = tf.shape(pixels)[:2]
        size = tf.cast(original, tf.float32)
        fit = tf.cast(tf.minimum(size / tf.reduce_max(size / SIZE), SIZE), tf.int32)
        pixels = tf.image.resize(pixels, fit, method="bilinear", antialias=True)
        pixels = tf.pad(pixels, [[0, SIZE - fit[0]], [0, SIZE - fit[1]], [0, 0]], constant_values=0.5)
        pixels.set_shape((SIZE, SIZE, 3))
        pixels = (pixels - CLIP_MEAN) / CLIP_STD
        return example["image/id"], original, pixels

    dataset = builder.as_dataset(split=split, shuffle_files=False).map(resize)
    return dataset.as_numpy_iterator(), names, expected, split


def text_queries(names, tf, tokenizer, model, device, torch):
    for template in PROMPTS:
        prompts = tf.strings.lower([template.format(name) for name in names])
        prompts = tf.strings.regex_replace(prompts, r"[^a-z0-9-# ]", " ")
        prompts = tf.strings.regex_replace(prompts, r"\s+", " ")
        prompts = tf.strings.regex_replace(prompts, r"-+", "-")
        prompts = tf.strings.regex_replace(tf.strings.strip(prompts), r"([^^])#+", r"\1")
        ids = [
            ([tokenizer.bos_token_id, *tokenizer.encode(text.decode(), add_special_tokens=False),
              tokenizer.eos_token_id] + [0] * 16)[:16]
            for text in prompts.numpy()
        ]
        tokens = torch.tensor(ids, dtype=torch.long)
        yield torch.cat([
            model.owlvit.get_text_features(input_ids=chunk.to(device))
            for chunk in tokens.split(128)
        ])


def top_detection_indices(scores, limit, np):
    limit = min(limit, scores.size)
    if limit == 0:
        return np.empty(0, dtype=np.intp)
    if np.isnan(scores).any():
        return np.argsort(-scores, kind="stable")[:limit]
    cutoff = np.partition(scores, scores.size - limit)[-limit]

    # JAX top_k assigns a smaller flattened index first when scores tie.
    above = np.flatnonzero(scores > cutoff)
    above = above[np.argsort(-scores[above], kind="stable")]
    tied = np.flatnonzero(scores == cutoff)[:limit - above.size]
    return np.concatenate((above, tied))


def format_predictions(scores, boxes, image_id, height, width, np):
    flattened = scores.reshape(-1)
    indices = top_detection_indices(flattened, 300, np)
    fractions = np.array([width, height, width, height]) / max(width, height) + 1e-6
    for index in indices:
        patch, label = divmod(int(index), scores.shape[-1])
        if label == 0:
            continue
        cx, cy, w, h = np.clip(boxes[patch] / fractions, 0.0, 1.0)
        yield {
            "image_id": image_id,
            "category_id": label + 1,
            "bbox": [float((cx - w / 2) * width), float((cy - h / 2) * height),
                     float(w * width), float(h * height)],
            "score": float(flattened[index]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--native-data-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT / "weights")
    parser.add_argument("--phase", choices=["smoke", "full"], required=True)
    parser.add_argument("--image-start", type=int, default=0)
    parser.add_argument("--image-stop", type=int)
    parser.add_argument("--device", choices=["musa:0"], default="musa:0")
    args = parser.parse_args()
    output = args.output_root
    output.mkdir(parents=True, exist_ok=False)
    status = {"state": "running", "phase": args.phase, "device": args.device}
    write(output, "status.json", status)
    try:
        run(args, status)
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        raise
    finally:
        write(output, "status.json", status)


def run(args, status):
    bundled_overlay = Path(sys.prefix) / "overlays" / "npu-owlvit-scenic-cpu-preprocess"
    default_overlay = bundled_overlay if bundled_overlay.is_dir() else Path(sys.prefix).parent / "npu-owlvit-scenic-cpu-preprocess"
    overlay = Path(os.environ.get("OWL_SCENIC_PREPROCESS_ROOT", default_overlay)).resolve()
    sys.path.insert(0, str(overlay))

    import numpy as np
    import tensorflow as tf
    import tensorflow_datasets as tfds
    import torch
    import torch_musa  # Registers the Ascend device.
    from transformers import CLIPTokenizer, OwlViTConfig, OwlViTForObjectDetection

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    if not torch.musa.is_available():
        raise RuntimeError("Ascend device musa:0 is unavailable")
    device = torch.device(args.device)
    torch.musa.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False

    samples, names, expected, split = load_inputs(
        args.native_data_root, args.phase, tf, tfds, args.image_start, args.image_stop,
    )
    status.update(split=split, total_images=19809)
    weight = args.model_root / "google/owlvit-large-patch14"
    report_path = args.native_data_root / "checkpoint_conversion_report.json"
    report = json.loads(report_path.read_text())
    weight_sha = sha256(weight / "pytorch_model.bin")
    if (report["status"] != "verified" or not report["roundtrip_exact"]
            or report["roundtrip_max_abs_error"] != 0 or weight_sha != report["source_weight_sha256"]):
        raise ValueError("HF weights do not match the roundtrip-verified Scenic checkpoint")

    config = OwlViTConfig.from_pretrained(weight, local_files_only=True)
    # Scenic's L/14 partitions the converted text projection into 12 heads.
    config.text_config.num_attention_heads = 12
    model = OwlViTForObjectDetection.from_pretrained(
        weight, config=config, attn_implementation="eager", local_files_only=True
    ).eval().to(device)
    # Match the Scenic merge LayerNorm and the Flax box MLP GELU.
    model.layer_norm.eps = 1e-6
    model.box_head.gelu = torch.nn.GELU(approximate="tanh")
    tokenizer = CLIPTokenizer(vocab_file=str(weight / "vocab.json"), merges_file=str(weight / "merges.txt"))

    predictions, completed, seconds = [], [], []
    with torch.inference_mode():
        ensemble = list(text_queries(names, tf, tokenizer, model, device, torch))
        for image_id, original, pixels in samples:
            image_id = int(image_id)
            height, width = map(int, original)
            inputs = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
            torch.musa.synchronize(device)
            start = perf_counter()
            feature_map, _ = model.image_embedder(inputs)
            patches = feature_map.flatten(1, 2)
            boxes = model.box_predictor(patches, feature_map)[0]
            logits = torch.stack([
                model.class_predictor(patches, queries[None], query_mask=None)[0]
                for queries in ensemble
            ]).mean(0)
            scores = logits.sigmoid()[0]
            torch.musa.synchronize(device)
            seconds.append(perf_counter() - start)
            predictions.extend(format_predictions(
                scores.cpu().numpy(), boxes.cpu().numpy(), image_id, height, width, np
            ))
            completed.append(image_id)
            if len(completed) % 100 == 0:
                print(f"Scenic-protocol predictions completed: {len(completed)}/{expected}", flush=True)
    if len(completed) != expected or len(set(completed)) != expected:
        raise RuntimeError(f"Unexpected image coverage for {split}: {len(completed)}/{expected}")
    write(args.output_root, "predictions_validation.json", predictions)
    write(args.output_root, "expected_ids.json", completed)
    write(args.output_root, "coverage_progress.json", {"completed_image_ids": completed})
    write(args.output_root, "timing.json", {
        "device": args.device,
        "scope": "Synchronized FP32 image forward and detection heads, including first call",
        "model_calls": len(seconds),
        "model_call_seconds": sum(seconds),
        "calls_seconds": seconds,
    })
    status.update(
        state="partial_complete" if expected < 19809 else "complete",
        completed_images=len(completed), image_ids=completed,
        source="Scenic 08ee9dc4 validation protocol on S5000 PyTorch",
        weight_sha256=weight_sha, scoring="Project COCO bbox AP in evaluate.py",
    )
    print(f"Scenic-protocol predictions completed: {len(completed)}/{expected}", flush=True)


if __name__ == "__main__":
    main()
