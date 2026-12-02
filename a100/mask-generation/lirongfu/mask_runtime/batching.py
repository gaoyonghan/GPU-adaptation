"""Describe the execution policy actually used by each backend."""

PROMPT_BATCH_BACKENDS = {"sam_hf", "slim_onnx", "sam3_onnx"}


def batching_description(spec, args):
    backend = spec["backend"]
    if backend in PROMPT_BATCH_BACKENDS:
        return {
            "strategy": "prompt_batch",
            "image_batch_size": 1,
            "prompt_batch_size": 1 if args.request else args.batch_size,
        }
    if backend == "falcon":
        return {
            "strategy": "paged_requests",
            "max_concurrent_sequences": spec["execution_profile"]["engine"][
                "max_batch_size"
            ],
        }
    if backend in {"video", "sec", "sam31"}:
        return {"strategy": "native_video_propagation"}
    if backend == "medical":
        return {"strategy": "per_slice_organ_box", "prompt_batch_size": 1}
    if backend == "finegrain":
        return {"strategy": "per_image_box", "image_batch_size": 1}
    if backend == "gold":
        if args.request or args.max_samples:
            return {"strategy": "single_image_text_query", "query_batch_size": 1}
        from .records import GOLD_SUBSETS

        return {
            "strategy": "native_gold_config",
            "config_files": [
                f"sam3/train/configs/gold_image_evals/sam3_gold_image_{subset}.yaml"
                for subset in GOLD_SUBSETS
            ],
        }
    raise ValueError(f"Unknown backend: {backend}")
