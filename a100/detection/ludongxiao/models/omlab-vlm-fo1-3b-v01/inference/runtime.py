"""Use the upstream VLM-FO1 architecture with S5000-compatible operators."""

import copy
import os
import sys


def open_model(root, device):
    import torch
    from torchvision.ops import roi_align

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(root / "inference/vendor"))
    from transformers import AutoTokenizer
    from vlm_fo1.model import OmChatQwen25VLForCausalLM
    from vlm_fo1.model.multimodal_visual_prompt_encoder import hybrid_finegrained_region_encoder as region_encoder

    def roi_align_compatible(features, boxes, *args, **kwargs):
        if features.device.type == "cpu":
            return roi_align(features, boxes, *args, **kwargs)
        output = roi_align(features.cpu(), [entry.cpu() for entry in boxes], *args, **kwargs)
        return output.to(features.device)

    region_encoder.roi_align = roi_align_compatible
    weights = root / "weights"
    tokenizer = AutoTokenizer.from_pretrained(weights, use_fast=False, local_files_only=True)
    model, loading = OmChatQwen25VLForCausalLM.from_pretrained(
        str(weights), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True, low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    if any(loading.values()):
        raise RuntimeError(f"Unsigned initialization or model mismatch: {loading}")
    model = model.eval().to(device)
    config = copy.deepcopy(model.generation_config)
    config.do_sample = False
    config.temperature = 1.0
    config.top_p = 1.0
    config.top_k = 50
    model.generation_config = config
    processors = (model.get_vision_tower().image_processor, model.get_vision_tower_aux().image_processor)
    return tokenizer, model, processors


def prepare(tokenizer, model, processors, path, proposals, device):
    from vlm_fo1.mm_utils import prepare_inputs

    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": str(path)}},
            {"type": "text", "text": proposals["conversations"][0]["value"]},
        ],
        "bbox_list": proposals["bbox_list"],
    }]
    inputs = prepare_inputs(
        "VLM-FO1_Qwen2.5-VL-3B-v01", model, processors, tokenizer, messages,
        device=str(device), max_tokens=4096, temperature=0.0, do_sample=False,
    )
    for key in ("streamer", "temperature", "top_p"):
        inputs.pop(key)
    return inputs


def decode(text, proposals, classes):
    from vlm_fo1.mm_utils import extract_predictions_to_indexes

    results = []
    unknown_labels = 0
    invalid_indices = 0
    for label, indices in extract_predictions_to_indexes(text).items():
        if label not in classes:
            unknown_labels += len(indices)
            continue
        for index in sorted(indices):
            if not 0 <= index < len(proposals["bbox_list"]):
                invalid_indices += 1
                continue
            x1, y1, x2, y2 = proposals["bbox_list"][index]
            score = proposals["score_list"][index]
            results.append(dict(
                image_id=proposals["id"], category_id=classes[label],
                bbox=[x1, y1, x2 - x1, y2 - y1], score=score,
            ))
    return results, unknown_labels, invalid_indices
