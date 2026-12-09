"""OppaiOracle V1.1 FP32 eager inference and shared multilabel exchange."""

import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from classification import file_hash, read, write

SCHEMA = "model-eval/score-multilabel/v1"
UPSTREAM_REFERENCE = "https://github.com/grio43/OppaiOracle/tree/2bb0163a8643e1b3daf8755725abce79b111cc88"


class EncoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.scale = (width // self.heads) ** -0.5
        self.norm1 = nn.LayerNorm(width, eps=cfg["layer_norm_eps"])
        self.norm2 = nn.LayerNorm(width, eps=cfg["layer_norm_eps"])
        self.qkv = nn.Linear(width, 3 * width, bias=cfg["attention_bias"])
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, cfg["intermediate_size"]), nn.GELU(),
                                 nn.Identity(), nn.Linear(cfg["intermediate_size"], width))

    def forward(self, tokens, ignored_keys):
        batch, length, width = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = (part.transpose(1, 2).contiguous() for part in qkv.unbind(2))
        key = key.transpose(-2, -1)
        mask = ignored_keys[:, None, None, :]
        # Limit the temporary attention matrix without changing the batch or its key space.
        attended = []
        for query_chunk in query.split(128, dim=-2):
            logits = (query_chunk @ key) * self.scale
            logits.masked_fill_(mask, float("-inf"))
            attended.append(logits.softmax(dim=-1) @ value)
        attention = torch.cat(attended, dim=-2).transpose(1, 2).reshape(batch, length, width)
        tokens = tokens + self.proj(attention)
        return tokens + self.mlp(self.norm2(tokens))


class OracleViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, patch = cfg["hidden_size"], cfg["patch_size"]
        self.patch_embed = nn.Conv2d(cfg["num_channels"], width, patch, stride=patch)
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.pos_embed = nn.Parameter(torch.empty(1, 1 + (cfg["image_size"] // patch) ** 2, width))
        self.blocks = nn.ModuleList(EncoderBlock(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.norm = nn.LayerNorm(width, eps=cfg["layer_norm_eps"])
        self.tag_head = nn.Linear(width, cfg["num_labels"])

    def forward(self, pixels, ignored_keys):
        embedded = self.patch_embed(pixels).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls_token.expand(len(pixels), -1, -1), embedded), dim=1) + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens, ignored_keys)
        return self.tag_head(self.norm(tokens[:, 0])).clamp(-15.0, 15.0)


def bundle_records(data_dir, expected_count):
    items = [json.loads(line) for line in (data_dir / "general_tags.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [int(row["id"]) for row in items]
    if len(items) != expected_count or ids != sorted(set(ids)):
        raise ValueError("Complete release membership or order differs")
    references = {}
    for row in items:
        archive_name, image_name = row["shard"], row["member"]
        if Path(archive_name).name != archive_name or Path(image_name).name != image_name:
            raise ValueError("Unexpected archive path in the manifest")
        if Path(image_name).stem != row["id"] or not isinstance(row["tags"], list):
            raise ValueError("Image ID or general tags differ")
        references.setdefault(archive_name, set()).add(image_name)
    offsets = {}
    for archive_name, expected in sorted(references.items()):
        with tarfile.open(data_dir / archive_name, "r:") as archive:
            found = {member.name: (member.offset_data, member.size) for member in archive
                     if member.isfile() and not member.name.endswith(".txt")}
        if set(found) != expected:
            raise ValueError(f"Archive coverage mismatch: {archive_name}")
        offsets[archive_name] = found
    for row in items:
        archive_name = row["shard"]
        yield row, (data_dir / archive_name, *offsets[archive_name][row["member"]])


class OracleImages:
    def __init__(self, records, preprocessing):
        self.records = records
        self.size = preprocessing["image_size"]
        self.patch = preprocessing["patch_size"]
        self.pad = tuple(preprocessing["pad_color_rgb"])
        self.mean = np.asarray(preprocessing["normalize_mean"], dtype=np.float32)
        self.std = np.asarray(preprocessing["normalize_std"], dtype=np.float32)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        archive, offset, length = self.records[index]
        with archive.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read(length)
        if len(raw) != length:
            raise ValueError(f"Short read: {archive.name} at {offset}")
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
            scale = min(1.0, self.size / max(image.size))
            width, height = (max(1, round(value * scale)) for value in image.size)
            left, top = (self.size - width) // 2, (self.size - height) // 2
            canvas = Image.new("RGB", (self.size, self.size), self.pad)
            canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (left, top))
        pixels = ((np.asarray(canvas, dtype=np.float32) / 255 - self.mean) / self.std).transpose(2, 0, 1)
        # A patch is ignored when at least 90% of its pixels are letterbox padding.
        grid = self.size // self.patch
        pad_mask = np.ones((self.size, self.size), dtype=bool)
        pad_mask[top:top + height, left:left + width] = False
        patch_mask = pad_mask.reshape(grid, self.patch, grid, self.patch).mean(axis=(1, 3))
        ignored = np.concatenate(([False], (patch_mask >= 0.9).reshape(-1)))
        return index, torch.from_numpy(pixels), torch.from_numpy(ignored), hashlib.sha256(raw).hexdigest()


def run_oracle(run, summary, spec, data_dir, weight_dir, device, batch_size, workers, init_worker):
    from safetensors.torch import load_file

    paired = list(bundle_records(data_dir, spec["count"]))
    summary["dataset"]["label_sources"] = read(data_dir / "label_provenance.json")["annotation_files"]
    cfg = read(weight_dir / "config.json")
    preprocessing = read(weight_dir / "preprocessing.json")
    if (cfg["image_size"], cfg["num_labels"], cfg["patch_size"]) != (448, 19294, 16):
        raise ValueError("Expected OppaiOracle V1.1 448-pixel checkpoint")
    vocabulary = read(weight_dir / "vocabulary.json")["index_to_tag"]
    names = [vocabulary[str(i)] if isinstance(vocabulary, dict) else vocabulary[i]
             for i in range(cfg["num_labels"])]
    if [str(tag).upper() for tag in names[:2]] != ["<PAD>", "<UNK>"] or len(set(names)) != len(names):
        raise ValueError("Unexpected reserved tags or duplicate tag names")
    tag_to_id = {name: index for index, name in enumerate(names) if index >= 2}
    threshold = read(weight_dir / "pr_thresholds.json")["macro_single_threshold"]["support_ge_1"]["pr_breakeven"]["threshold"]
    records, samples = [], []
    missing_tags = 0
    for row, location in paired:
        tags = set(row["tags"])
        targets = sorted(tag_to_id[tag] for tag in tags if tag in tag_to_id)
        missing_tags += len(tags) - len(targets)
        records.append(location)
        samples.append({"sample_id": row["id"], "labels": targets})
    if not any(sample["labels"] for sample in samples):
        raise ValueError("Danbooru general tags did not match the model vocabulary")
    summary["dataset"].update(unmapped_general_tag_assignments=missing_tags,
                              samples_without_in_vocab_tags=sum(not sample["labels"] for sample in samples))
    summary["settings"].update(query_chunk_size=128, threshold=threshold, attention="eager")
    model = OracleViT(cfg).eval()
    model.load_state_dict(load_file(weight_dir / "model.safetensors"), strict=True)
    model.to(device=device, dtype=torch.float32)
    dataset = OracleImages(records, preprocessing)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False,
                        worker_init_fn=init_worker)
    bundle = run / "standardized_multilabel"
    bundle.mkdir()
    output = np.lib.format.open_memmap(bundle / "scores.npy", mode="w+", dtype=np.float32,
                                       shape=(len(paired), len(names)))
    count = 0
    seconds = 0.0
    with torch.inference_mode(), (run / "run.log").open("a", encoding="utf-8") as log:
        for batch, (indices, pixels, masks, hashes) in enumerate(loader, 1):
            pixels, masks = pixels.to(device=device, dtype=torch.float32), masks.to(device)
            if batch == 1:
                model(pixels, masks)
            torch.musa.synchronize()
            start = time.perf_counter()
            logits = model(pixels, masks)
            torch.musa.synchronize()
            seconds += time.perf_counter() - start
            if logits.device != device or logits.dtype != torch.float32 or logits.shape != (len(indices), len(names)):
                raise ValueError("Unexpected OppaiOracle output device, precision, or shape")
            if indices.tolist() != list(range(count, count + len(indices))):
                raise ValueError("Danbooru sample order differs")
            values = logits.cpu().sigmoid().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Non-finite OppaiOracle score")
            output[count:count + len(indices)] = values
            for idx, digest in zip(indices.tolist(), hashes):
                samples[idx]["image_sha256"] = digest
            count += len(indices)
            if batch == 1 or batch % 20 == 0 or count == len(paired):
                message = f"Progress {count}/{len(paired)}"
                print(message, flush=True)
                print(message, file=log, flush=True)
    output.flush()
    del output
    if count != len(paired):
        raise ValueError("Incomplete OppaiOracle prediction coverage")
    summary["evaluated_count"] = count
    summary["timing"] = dict(forward_seconds=seconds, timed_images=count, measured_batches=batch,
                             forward_ms_per_image=1000 * seconds / count,
                             scope="MUSA synchronized forward only, excluding one warmup")
    write(bundle / "annotations.json", {
        "categories": [{"id": index, "name": name} for index, name in enumerate(names)],
        "samples": samples,
    })
    write(bundle / "protocol.json", {
        "schema": SCHEMA, "scoring_ready": True, "prediction_count": count,
        "completed_sample_ids": [row["sample_id"] for row in samples],
        "artifact_sha256": {name: file_hash(bundle / name) for name in ("annotations.json", "scores.npy")},
        "dataset": summary["dataset"], "timing": summary["timing"],
        "model": {"model_id": spec["model_id"], "revision": spec["revision"], "implementation_reference": UPSTREAM_REFERENCE},
        "evaluation": {"category_ids": list(range(2, len(names))), "threshold": threshold},
        "native_execution": [dict(summary["execution"], settings=summary["settings"])],
        "limitations": ["Exact general-tag name mapping; vocabulary-out positives are recorded in the dataset metadata.",
                        "Unmarked in-vocabulary tags are evaluated as negatives.",
                        "Training overlap with the chosen Danbooru release is unverified."],
    })
    write(run / "inference_output.json", {
        "state": "completed", "task": "classification", "bundles": [bundle.name],
    })
