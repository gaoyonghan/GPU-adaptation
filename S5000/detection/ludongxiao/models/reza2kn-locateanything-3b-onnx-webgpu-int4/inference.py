"""Run the released LocateAnything INT4 vision and KV-cache graphs on their WebGPU backend."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

MODEL_DIR = Path(__file__).resolve().parent
DATASET = MODEL_DIR.parents[3] / "dataset/refcoco-benchmark"
PATCH, MERGE, PATCH_LIMIT = 14, 2, 256
IMAGE_TOKEN, BOX_START, BOX_END = 151665, 151668, 151669
END_TOKENS = {151643, 151645}
FIRST_COORD = 151677
LAYERS, KV_HEADS, HEAD_DIM = 36, 2, 128
KV_NAMES = [f"{kind}_{layer}" for layer in range(LAYERS) for kind in ("key", "value")]


def image_tensor(path, fixed_grid=False):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if fixed_grid:
        width, height = 20 * PATCH, 14 * PATCH
    else:
        width, height = image.size
        patches = (width // PATCH) * (height // PATCH)
        if patches > PATCH_LIMIT:
            scale = math.sqrt(PATCH_LIMIT / patches)
            width, height = int(width * scale), int(height * scale)
        multiple = PATCH * MERGE
        width = math.ceil(width / multiple) * multiple
        height = math.ceil(height / multiple) * multiple
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    rows, cols = height // PATCH, width // PATCH
    pixels = np.asarray(image, dtype=np.float32) / np.float32(127.5) - np.float32(1)
    tiles = pixels.reshape(rows, PATCH, cols, PATCH, 3).transpose(0, 2, 4, 1, 3)
    return np.ascontiguousarray(tiles.reshape(rows * cols, 3, PATCH, PATCH)), np.array([[rows, cols]], np.int64)


def create_sessions(weights, adapter_index, profiling, output):
    import onnxruntime_ep_webgpu as webgpu

    ort.register_execution_provider_library("locateanything_webgpu", webgpu.get_library_path())
    device = next(d for d in ort.get_ep_devices() if d.ep_name == webgpu.get_ep_name())
    sessions = []
    for name in ("vision_mlp_int4", "language_tail_kv_int4"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.enable_profiling = profiling
        options.profile_file_prefix = str(output / name)
        options.add_provider_for_devices([device], {"adapterIndex": str(adapter_index)})
        session = ort.InferenceSession(str(weights / "onnx" / f"{name}.onnx"), sess_options=options)
        if session.get_providers()[0] != webgpu.get_ep_name():
            raise RuntimeError(f"{name} failed to initialize WebGPU")
        sessions.append(session)
    return sessions


class LocateAnything:
    def __init__(self, weights, vision, language, fixed_grid=False):
        self.vision = vision
        self.language = language
        self.fixed_grid = fixed_grid
        self.tokenizer = Tokenizer.from_file(str(weights / "tokenizer.json"))
        folder = weights / "onnx"
        meta = json.loads((folder / "embed_tokens_int4_meta.json").read_text())
        self.packed = np.memmap(folder / meta["packed_file"], np.uint8, "r", shape=tuple(meta["packed_shape"]))
        self.scales = np.memmap(folder / meta["scales_file"], "<f2", "r", shape=tuple(meta["scales_shape"]))
        self.block_size = meta["block_size"]
        self.zero_point = meta["zero_point"]

    def embeddings(self, tokens):
        packed = self.packed[tokens]
        values = np.empty((len(tokens), packed.shape[-1] * 2), np.float32)
        values[:, ::2] = packed & 15
        values[:, 1::2] = packed >> 4
        values -= self.zero_point
        values.reshape(len(tokens), -1, self.block_size)[:] *= self.scales[tokens, :, None]
        return values

    def encode_image(self, path):
        patches, grid = image_tensor(path, self.fixed_grid)
        start = perf_counter()
        visual, = self.vision.run(None, {"pixel_values": patches, "image_grid_hws": grid})
        return visual, perf_counter() - start

    def prompt_ids(self, visual, expression):
        prompt = (
            "<|im_start|>system\nYou are a helpful assistant.\n<|im_end|>\n"
            "<|im_start|>user\n<image 1><img>" + "<IMG_CONTEXT>" * len(visual)
            + "</img>Locate all the instances that matches the following description: "
            + expression + ".<|im_end|>\n<|im_start|>assistant\n"
        )
        return np.asarray(self.tokenizer.encode(prompt, add_special_tokens=False).ids, dtype=np.int64)

    def locate(self, visual, expression, max_tokens):
        ids = self.prompt_ids(visual, expression)
        embeds = self.embeddings(ids)
        embeds[ids == IMAGE_TOKEN] = visual
        empty = np.empty((1, KV_HEADS, 0, HEAD_DIM), np.float32)
        cache = [empty] * len(KV_NAMES) if hasattr(self.language, "run") else None
        positions = np.arange(len(ids), dtype=np.int64)
        tokens, coords, coordinate_logp = [], [], []
        box = score = None
        in_box, forward_seconds = False, 0.0
        for _ in range(max_tokens):
            start = perf_counter()
            if hasattr(self.language, "run"):
                feeds = {
                    "input_ids": ids[None], "inputs_embeds": embeds[None],
                    "attention_mask": np.ones((1, int(positions[-1]) + 1), np.int64),
                    "position_ids": positions[None],
                    **{f"past_{name}": value for name, value in zip(KV_NAMES, cache)},
                }
                logits, *cache = self.language.run(None, feeds)
                values = logits[0, -1]
            else:
                values, cache = self.language.forward(embeds[None], positions[None], cache)
            forward_seconds += perf_counter() - start
            if not np.isfinite(values).all():
                raise RuntimeError("Non-finite language logits")
            token = int(np.argmax(values))
            tokens.append(token)
            if token in END_TOKENS:
                break
            if token == BOX_START:
                in_box, coords, coordinate_logp = True, [], []
            elif token == BOX_END and in_box:
                in_box = False
                if len(coords) == 4 and coords[2] > coords[0] and coords[3] > coords[1]:
                    box = coords
                    score = math.exp(sum(coordinate_logp) / 4)
                    break
            elif in_box and FIRST_COORD <= token <= FIRST_COORD + 1000:
                coords.append(token - FIRST_COORD)
                coordinate_logp.append(-math.log(float(np.exp(values - values[token]).sum())))
            ids = np.array([token], np.int64)
            embeds = self.embeddings(ids)
            positions = np.array([positions[-1] + 1], np.int64)
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        return box, score, forward_seconds, len(tokens), text


class BoxDecoder:
    def __init__(self):
        self.tokens = []
        self.coords = []
        self.log_probs = []
        self.in_box = False
        self.done = False
        self.box = None
        self.score = None

    def accept(self, token, logits):
        self.tokens.append(token)
        if token in END_TOKENS:
            self.done = True
        elif token == BOX_START:
            self.in_box = True
            self.coords, self.log_probs = [], []
        elif token == BOX_END and self.in_box:
            self.in_box = False
            if len(self.coords) == 4 and self.coords[2] > self.coords[0] and self.coords[3] > self.coords[1]:
                self.box = self.coords
                self.score = math.exp(sum(self.log_probs) / 4)
                self.done = True
        elif self.in_box and FIRST_COORD <= token <= FIRST_COORD + 1000:
            self.coords.append(token - FIRST_COORD)
            self.log_probs.append(-math.log(float(np.exp(logits - logits[token]).sum())))


def locate_batch(model, visual, queries, max_tokens):
    sequences = [model.prompt_ids(visual, query["text"]) for query in queries]
    batch_size = len(sequences)
    width = max(map(len, sequences))
    mask = np.zeros((batch_size, width), np.int64)
    ids = np.full((batch_size, width), 151643, np.int64)
    for index, sequence in enumerate(sequences):
        mask[index, -len(sequence):] = 1
        ids[index, -len(sequence):] = sequence
    embeds = model.embeddings(ids.ravel()).reshape(batch_size, width, -1)
    for row, row_ids in zip(embeds, ids):
        row[row_ids == IMAGE_TOKEN] = visual

    positions = np.maximum(np.cumsum(mask, axis=1) - 1, 0)
    decoders = [BoxDecoder() for _ in sequences]
    cache, forward_seconds = None, 0.0
    for _ in range(max_tokens):
        start = perf_counter()
        logits, cache = model.language.forward(embeds, positions, cache, mask)
        forward_seconds += perf_counter() - start
        if not np.isfinite(logits).all():
            raise RuntimeError("Non-finite language logits")
        next_ids = np.argmax(logits, axis=1)
        for decoder, token, row in zip(decoders, next_ids, logits):
            if not decoder.done:
                decoder.accept(int(token), row)
        if all(decoder.done for decoder in decoders):
            break
        embeds = model.embeddings(next_ids)[:, None]
        positions = positions[:, -1:] + 1
        mask = np.pad(mask, ((0, 0), (0, 1)), constant_values=1)
    return [
        (decoder.box, decoder.score, forward_seconds / batch_size, len(decoder.tokens),
         model.tokenizer.decode(decoder.tokens, skip_special_tokens=False))
        for decoder in decoders
    ]


def run(args):
    args.output.mkdir(parents=True)
    if args.backend == "musa":
        from musa_language import MusaLanguage

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        vision = ort.InferenceSession(str(args.weights / "onnx/vision_mlp_int4.onnx"),
                                      sess_options=options, providers=["CPUExecutionProvider"])
        language = MusaLanguage(args.weights)
    else:
        vision, language = create_sessions(args.weights, args.adapter, args.profile, args.output)
    model = LocateAnything(args.weights, vision, language, fixed_grid=True)
    images = json.loads((args.dataset / "refcoco_unc_val.json").read_text())[args.start:args.stop]
    print(f"Loaded {args.backend} runtime for {len(images)} images", flush=True)
    if args.warmup:
        image = images[0]
        path = args.dataset / "images" / image["file_name"]
        for _ in range(args.warmup):
            visual, _ = model.encode_image(path)
            model.locate(visual, image["queries"][0]["text"], args.max_tokens)
    with (args.output / "queries.jsonl").open("w", encoding="utf-8") as stream:
        for index, image in enumerate(images, 1):
            visual, vision_seconds = model.encode_image(args.dataset / "images" / image["file_name"])
            if index == 1:
                print(f"First timed vision forward {vision_seconds:.3f} seconds", flush=True)
            queries = image["queries"][:1] if args.first_query else image["queries"]
            if args.backend == "musa" and args.batch:
                results = locate_batch(model, visual, queries, args.max_tokens)
            else:
                results = [model.locate(visual, query["text"], args.max_tokens) for query in queries]
            for query, (box, score, language_seconds, tokens, text) in zip(queries, results):
                stream.write(json.dumps({
                    "sentence_id": query["sentence_id"], "image_id": image["image_id"],
                    "box_1000": box, "score": score, "vision_seconds": vision_seconds / len(queries),
                    "language_seconds": language_seconds, "output_tokens": tokens, "output": text,
                    "language_batch_size": len(queries) if args.batch else 1,
                }, ensure_ascii=False) + "\n")
            stream.flush()
            if index == 1 or index % 25 == 0 or index == len(images):
                print(f"{args.backend}: {index}/{len(images)} images", flush=True)
    if args.profile and args.backend == "webgpu":
        vision.end_profiling()
        language.end_profiling()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--weights", type=Path, default=MODEL_DIR / "weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["webgpu", "musa"], default="webgpu")
    parser.add_argument("--adapter", type=int, default=4, help="Dawn physical adapter index")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--first-query", action="store_true", help="Run one expression per image for testing")
    parser.add_argument("--batch", action="store_true", help="Decode expressions from each image together on MUSA")
    parser.add_argument("--profile", action="store_true")
    run(parser.parse_args())
