"""Measure Aryn Deformable DETR on the ICDAR 2023 DocLayNet competition pages."""

import argparse
import csv
import os
from pathlib import Path
import shutil
from statistics import mean
import sys
from time import perf_counter
from types import MethodType

from PIL import Image
import torch
import torch_musa
from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection, DeformableDetrImageProcessor
from transformers import __version__ as transformers_version

MODEL_DIR = Path(__file__).resolve().parent
PROJECT = MODEL_DIR.parents[3]
sys.path.insert(0, str(PROJECT / "detection"))
from evaluate import COCO_SCHEMA, POLICY, file_hash, read, write

MODEL = "Aryn/deformable-detr-DocLayNet"
REVISION = "d5503a90ae08dd43565de6984a5dd7924cad2400"
WEIGHTS = MODEL_DIR / "weights"
DATASET = PROJECT / "dataset/doclaynet-icdar2023-competition"
TOP_K = 100
WARMUP = 20


def gen_encoder_output_proposals(self, encoded, padding_mask, spatial_shapes):
    batch = encoded.shape[0]
    candidates, valid_centers = [], []
    start = 0
    for level, (height, width) in enumerate(spatial_shapes):
        stop = start + height * width
        padding = padding_mask[:, start:stop].reshape(batch, height, width)
        valid_height = (~padding[:, :, 0]).sum(dim=1)
        valid_width = (~padding[:, 0, :]).sum(dim=1)
        size = torch.stack((valid_width, valid_height), dim=-1).view(batch, 1, 1, 2)
        y, x = torch.meshgrid(
            torch.arange(height, device=encoded.device),
            torch.arange(width, device=encoded.device),
            indexing="ij",
        )
        twice_center = torch.stack((2 * x + 1, 2 * y + 1), dim=-1)
        center = (twice_center / (2 * size)).to(encoded.dtype)
        box_size = torch.full_like(center, 0.05 * 2**level)
        proposals = torch.cat((center, box_size), dim=-1).reshape(batch, -1, 4)
        candidates.append(proposals)

        # Test the strict 0.01 and 0.99 center bounds before floating-point division.
        percentage = 50 * twice_center
        center_valid = ((percentage > size) & (percentage < 99 * size)).all(dim=-1)
        size_valid = ((box_size > 0.01) & (box_size < 0.99)).all(dim=-1)
        valid_centers.append((center_valid & size_valid).reshape(batch, -1))
        start = stop

    proposals = torch.cat(candidates, dim=1)
    invalid = (padding_mask | ~torch.cat(valid_centers, dim=1)).unsqueeze(-1)
    proposal_logits = torch.log(proposals / (1 - proposals)).masked_fill(invalid, float("inf"))
    object_queries = self.enc_output_norm(self.enc_output(encoded.masked_fill(invalid, 0.0)))
    return object_queries, proposal_logits


def load_model(device):
    config = DeformableDetrConfig.from_pretrained(WEIGHTS, local_files_only=True)
    config.use_timm_backbone = True
    config.use_pretrained_backbone = False
    config.disable_custom_kernels = True
    model, loading = DeformableDetrForObjectDetection.from_pretrained(
        WEIGHTS, config=config, use_safetensors=True, local_files_only=True,
        attn_implementation="eager", torch_dtype=torch.float32, output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(f"Checkpoint tensors did not match the architecture: {loading}")
    if device.type == "musa":
        model.model.gen_encoder_output_proposals = MethodType(gen_encoder_output_proposals, model.model)
    return model.eval().to(device)


def detect(model, processor, device, pages, timings_path):
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    elapsed_times, predictions = [], []
    with torch.inference_mode(), timings_path.open("w", newline="") as stream:
        timings = csv.writer(stream)
        timings.writerow(["image_id", "file_name", "forward_seconds"])
        for index, page in enumerate(pages):
            with Image.open(DATASET / "images" / page["file_name"]) as image:
                inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
            if index == 0:
                for _ in range(WARMUP):
                    model(**inputs)
            synchronize(device)
            start = perf_counter()
            result = model(**inputs)
            synchronize(device)
            elapsed = perf_counter() - start
            elapsed_times.append(elapsed)
            timings.writerow([page["id"], page["file_name"], elapsed])

            native, = processor.post_process_object_detection(
                result, threshold=0.0, target_sizes=[(page["height"], page["width"])], top_k=TOP_K,
            )
            for box, score, label in zip(native["boxes"].tolist(), native["scores"].tolist(), native["labels"].tolist()):
                x1, y1, x2, y2 = box
                if label != 0 and x2 > x1 and y2 > y1:
                    predictions.append(dict(image_id=page["id"], category_id=label,
                                            bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
            if (index + 1) % 100 == 0 or index + 1 == len(pages):
                print(f"{index + 1}/{len(pages)} pages", flush=True)
    return predictions, elapsed_times


def publish(output, truth, pages, predictions):
    bundle = output / "standardized_detection"
    bundle.mkdir()
    page_ids = [page["id"] for page in pages]
    full = len(pages) == len(truth["images"])
    if full:
        shutil.copyfile(DATASET / "annotations.json", bundle / "annotations.json")
    else:
        selected = set(page_ids)
        write(bundle / "annotations.json", dict(truth, images=pages, annotations=[
            box for box in truth["annotations"] if box["image_id"] in selected
        ]))
    write(bundle / "predictions.json", predictions)
    write(bundle / "protocol.json", dict(
        schema=COCO_SCHEMA, scoring_ready=True, evaluation=POLICY, model=MODEL,
        dataset=dict(id="docling-project/icdar2023-doclaynet", name="ICDAR 2023 DocLayNet Competition",
                     split="competition test", scope="full" if full else "subset",
                     aggregation="POOLED COCO bbox over all pages"),
        completed_image_ids=page_ids, prediction_count=len(predictions),
        artifact_sha256={name: file_hash(bundle / name) for name in ("annotations.json", "predictions.json")},
    ))
    write(output / "inference_output.json", dict(
        state="completed", task="detection", scoring_ready=True, bundles=[bundle.name],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--limit", type=int, metavar="N")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "musa":
        torch.musa.set_device(device)
    model = load_model(device)
    processor = DeformableDetrImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    truth = read(DATASET / "annotations.json")
    assert {row["id"]: row["name"] for row in truth["categories"]} == {
        label: name for label, name in model.config.id2label.items() if label != 0
    }
    pages = sorted(truth["images"], key=lambda page: page["id"])[:args.limit]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    predictions, elapsed = detect(model, processor, device, pages, output / "forward_timings.csv")
    write(output / "model_info.json", dict(
        repository=MODEL, revision=REVISION, labels=model.config.id2label,
        source_files={name: file_hash(WEIGHTS / name) for name in (
            "model.safetensors", "config.json", "preprocessor_config.json",
        )},
        processor=processor.to_dict(), torch_version=torch.__version__, transformers_version=transformers_version,
        attention="eager with PyTorch multiscale grid_sample",
        proposal_center_bounds="strict 0.01 and 0.99, integer comparisons before division on MUSA",
        top_k=TOP_K, score_threshold=0.0, nms=None,
    ))
    write(output / "run.json", dict(
        model=MODEL, dataset="ICDAR 2023 DocLayNet Competition", split="competition test", device=str(device),
        gpu_name=torch.musa.get_device_name(device) if device.type == "musa" else None,
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"), dtype="float32", tf32=False,
        batch_size=1, warmup=WARMUP, timed_images=len(pages), average_forward_ms_per_image=1000 * mean(elapsed),
        timing_scope="Synchronized model forward",
    ))
    publish(output, truth, pages, predictions)


if __name__ == "__main__":
    main()
