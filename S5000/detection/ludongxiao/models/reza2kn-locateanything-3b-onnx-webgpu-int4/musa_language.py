"""Run the published ONNX INT4 language weights with Qwen2 on MUSA."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch_musa
from transformers import Qwen2Config, Qwen2ForCausalLM


def unpack_nibbles(packed):
    values = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    values[..., ::2] = packed & 15
    values[..., 1::2] = packed >> 4
    return values


def dequantize(node, read_initializer):
    config = {attr.name: attr.i for attr in node.attribute}
    packed, scales, zero_points = (read_initializer(name) for name in node.input[1:])
    rows, groups, _ = packed.shape
    zeros = unpack_nibbles(zero_points.reshape(rows, -1))[:, :groups]
    matrix = unpack_nibbles(packed).astype(np.float32)
    matrix -= zeros[..., None]
    matrix *= scales.reshape(rows, groups, 1)
    return matrix.reshape(rows, -1)[:, :config["K"]]


class MusaLanguage:
    def __init__(self, weights, device="musa:0"):
        self.device = torch.device(device)
        torch.set_float32_matmul_precision("highest")
        torch.backends.mudnn.allow_tf32 = False
        torch.backends.musa.matmul.allow_tf32 = False
        config = Qwen2Config(**json.loads((weights / "config.json").read_text())["text_config"])
        config._attn_implementation = "eager"
        config.sliding_window = None
        config.tie_word_embeddings = False
        with torch.device("meta"):
            self.model = Qwen2ForCausalLM(config)
        self.model.model.embed_tokens = torch.nn.Identity()
        self.model.eval()

        root = weights / "onnx"
        graph = onnx.load(root / "language_tail_kv_int4.onnx", load_external_data=False).graph
        tensors = {tensor.name: tensor for tensor in graph.initializer}

        def read_initializer(name):
            return numpy_helper.to_array(tensors[name], base_dir=str(root))

        def to_musa(array):
            return torch.from_numpy(np.array(array, dtype=np.float32, order="C", copy=True)).to(self.device)

        state = {}
        for node in graph.node:
            if node.op_type == "MatMulNBits":
                name = node.input[1].removeprefix("lm.").removesuffix("_Q4")
                if node.name == "/lm/lm_head/MatMul_Q4":
                    name = "lm_head.weight"
                state[name] = to_musa(dequantize(node, read_initializer))
        for name in tensors.keys() - {key for key in tensors if key.endswith(("_Q4", "_scales", "_zero_points"))}:
            state[name.removeprefix("lm.")] = to_musa(read_initializer(name))
        self.model.load_state_dict(state, strict=True, assign=True)
        # The rotary inverse frequencies are derived from config and absent from the ONNX state.
        rotary = type(self.model.model.rotary_emb)(config=config, device=self.device)
        self.model.model.rotary_emb = rotary

    @torch.inference_mode()
    def forward(self, embeds, positions, cache, attention=None):
        result = self.model(
            inputs_embeds=torch.from_numpy(embeds).to(self.device),
            position_ids=torch.from_numpy(positions).to(self.device),
            attention_mask=torch.from_numpy(attention).to(self.device) if attention is not None else None,
            past_key_values=cache, use_cache=True, logits_to_keep=1,
        )
        logits = result.logits[:, -1].cpu().numpy()
        return logits[0] if attention is None else logits, result.past_key_values
