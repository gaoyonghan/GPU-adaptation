"""Measure a shard of COCO val2017 with Grounding DINO Base."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter
from types import MethodType

from PIL import Image
import torch
import torch_musa
from transformers import BertTokenizerFast, GroundingDinoConfig, GroundingDinoForObjectDetection
from transformers import GroundingDinoImageProcessor, __version__ as transformers_version

MODEL_DIR = Path(__file__).resolve().parent
PROJECT = MODEL_DIR.parents[3]
WEIGHTS = MODEL_DIR / "weights"
DATASET = PROJECT / "dataset/coco2017"
ANNOTATIONS = DATASET / "annotations/instances_val2017.json"
MODEL = "IDEA-Research/grounding-dino-base"
REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
TOP_K = 300
WARMUP = 20


def generate_encoder_output_proposals(self, encoded, padding_mask, spatial_shapes):
    batch = encoded.shape[0]
    candidates, valid_centers = [], []
    start = 0
    for level, (height, width) in enumerate(spatial_shapes.tolist()):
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
        center = twice_center / (2 * size)
        box_size = torch.full_like(center, 0.05 * 2**level)
        candidates.append(torch.cat((center, box_size), dim=-1).reshape(batch, -1, 4))

        # Compare centers to the strict 0.01 and 0.99 bounds without rounding a quotient.
        percent = 50 * twice_center
        center_valid = ((percent > size) & (percent < 99 * size)).all(dim=-1)
        size_valid = ((box_size > 0.01) & (box_size < 0.99)).all(dim=-1)
        valid_centers.append((center_valid & size_valid).reshape(batch, -1))
        start = stop

    proposals = torch.cat(candidates, dim=1)
    invalid = (padding_mask | ~torch.cat(valid_centers, dim=1)).unsqueeze(-1)
    logits = torch.log(proposals / (1 - proposals)).masked_fill(invalid, float("inf"))
    queries = self.enc_output_norm(self.enc_output(encoded.masked_fill(invalid, 0.0)))
    return queries, logits


def configure_torch(device):
    torch.set_float32_matmul_precision("highest")
    torch.backends.mudnn.allow_tf32 = False
    torch.backends.musa.matmul.allow_tf32 = False
    if device.type == "musa":
        torch.musa.set_device(device)


def load_model(device):
    config = GroundingDinoConfig.from_pretrained(WEIGHTS, local_files_only=True)
    config.disable_custom_kernels = True
    model, loading = GroundingDinoForObjectDetection.from_pretrained(
        WEIGHTS, config=config, use_safetensors=True, local_files_only=True,
        attn_implementation="eager", torch_dtype=torch.float32, output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(f"Checkpoint tensors did not match the architecture: {loading}")
    if device.type == "musa":
        model.model.generate_encoder_output_proposals = MethodType(generate_encoder_output_proposals, model.model)
    return model.eval().to(device)


def prepare_text(categories, max_tokens):
    names = [" ".join(row["name"].replace("_", " ").replace("(", " ").replace(")", " ").lower().split())
             for row in categories]
    caption = " . ".join(names) + " ."
    spans = []
    start = 0
    for name in names:
        end = start + len(name)
        spans.append((start, end))
        start = end + len(" . ")

    tokenizer = BertTokenizerFast.from_pretrained(WEIGHTS, local_files_only=True)
    encoded = tokenizer(caption, return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    assert len(offsets) <= max_tokens
    positive_map = torch.zeros(len(names), max_tokens)
    for category, (left, right) in enumerate(spans):
        for token, (start, end) in enumerate(offsets):
            if end > start and start < right and end > left:
                positive_map[category, token] = 1.0
    token_counts = positive_map.sum(dim=1, keepdim=True)
    assert torch.all(token_counts > 0)
    return caption, dict(encoded), positive_map / token_counts


def decode(output, image, positive_map, category_ids):
    probabilities = output.logits[0].cpu().sigmoid() @ positive_map.T
    scores, indexes = probabilities.flatten().topk(TOP_K)
    query_ids = indexes // len(category_ids)
    labels = indexes % len(category_ids)
    boxes = output.pred_boxes[0].cpu()[query_ids]
    centers, half_sizes = boxes[:, :2], boxes[:, 2:] / 2
    corners = torch.cat((centers - half_sizes, centers + half_sizes), dim=1)
    width, height = image["width"], image["height"]
    corners *= corners.new_tensor([width, height, width, height])
    corners[:, 0::2].clamp_(0, width)
    corners[:, 1::2].clamp_(0, height)
    return [dict(image_id=image["id"], category_id=category_ids[label], bbox=[x1, y1, x2-x1, y2-y1], score=score)
            for (x1, y1, x2, y2), score, label in zip(corners.tolist(), scores.tolist(), labels.tolist())
            if x2 > x1 and y2 > y1]


def run_frames(args, images, categories):
    device = torch.device(args.device)
    configure_torch(device)
    model = load_model(device)
    processor = GroundingDinoImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    caption, text, positive_map = prepare_text(categories, model.config.max_text_len)
    text = {name: tensor.to(device) for name, tensor in text.items()}
    category_ids = [row["id"] for row in categories]
    synchronize = torch.musa.synchronize if device.type == "musa" else torch.cpu.synchronize
    physical_device = os.environ.get("MUSA_VISIBLE_DEVICES", "0") if device.type == "musa" else "cpu"
    args.output.mkdir(parents=True)
    (args.output / "model_info.json").write_text(json.dumps(dict(
        model=MODEL, revision=REVISION, prompt=caption, prompt_tokens=text["input_ids"].shape[-1],
        category_ids=category_ids, processor=processor.to_dict(), transformers=transformers_version,
        torch=torch.__version__, warmup=args.warmup, batch_size=1, dtype="float32", tf32=False,
        attention="native PyTorch multiscale grid_sample for deformable attention",
        proposal_center_bounds="strict 0.01 and 0.99, integer comparisons before division on MUSA",
        positive_map="average of sigmoid probabilities for tokens belonging to each COCO category",
        top_k=TOP_K, nms=None, physical_device=physical_device,
    ), indent=2) + "\n")

    with (
        torch.inference_mode(),
        (args.output / "forward_timings.csv").open("w", newline="") as timing_stream,
        (args.output / "predictions.jsonl").open("w") as prediction_stream,
    ):
        timings = csv.writer(timing_stream)
        timings.writerow(["image_id", "file_name", "forward_seconds", "physical_device"])
        for index, image in enumerate(images):
            with Image.open(DATASET / "val2017" / image["file_name"]) as source:
                pixels = processor(images=source.convert("RGB"), return_tensors="pt").to(device)
            inputs = {**pixels, **text}
            if index == 0:
                for _ in range(args.warmup):
                    model(**inputs)
            synchronize(device)
            start = perf_counter()
            output = model(**inputs)
            synchronize(device)
            elapsed = perf_counter() - start
            timings.writerow([image["id"], image["file_name"], elapsed, physical_device])
            predictions = decode(output, image, positive_map, category_ids)
            prediction_stream.write(json.dumps(predictions, separators=(",", ":"), allow_nan=False) + "\n")
            if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(images):
                print(f"Device {physical_device}: {index + 1}/{len(images)} images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    args = parser.parse_args()
    truth = json.loads(ANNOTATIONS.read_text())
    images = sorted(truth["images"], key=lambda row: row["id"])[:args.limit]
    categories = sorted(truth["categories"], key=lambda row: row["id"])
    run_frames(args, images[args.shard_index::args.shards], categories)


if __name__ == "__main__":
    main()
