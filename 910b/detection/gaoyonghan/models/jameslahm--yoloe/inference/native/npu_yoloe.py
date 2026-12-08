"""Use the official YOLOE validator with Ascend and CPU-precomputed text."""
from pathlib import Path
import sys
import time
from unittest.mock import patch


def setup_device(repository, name):
    import torch
    import torch_npu  # noqa: F401 - registers the NPU backend

    sys.path[:0] = [str(repository), *(str(repository / "third_party" / name) for name in ("CLIP", "ml-mobileclip"))]
    device = torch.device(name)
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    torch.npu.matmul.allow_hf32 = False
    return device


def encode_text(weight, names, categories):
    import clip
    import mobileclip
    import torch
    from ultralytics.nn.text_model import MobileCLIP

    # Load the original checkpoint through the upstream wrapper. The two
    # upstream call sites use different tokenizers and must keep doing so.
    create = mobileclip.create_model_and_transforms
    def load_local(*args, **kwargs):
        return create(*args, **{**kwargs, "pretrained": str(weight)})

    with torch.inference_mode(), patch.object(mobileclip, "create_model_and_transforms", load_local):
        model = MobileCLIP("blt", torch.device("cpu"))
        def encode(tokens):
            return torch.cat([model.encode_text(batch) for batch in tokens.split(128)])

        vocab = encode(model.tokenizer(names))
        labels = encode(clip.tokenize(categories))
        tags = encode(clip.tokenize(names))
    return vocab, (tags, labels)


def validate(unfused_weight, prompt_weight, text_weight, names, categories,
             data, project, name, protocol, device):
    import torch
    from ultralytics import YOLOE
    from ultralytics.engine import validator
    from ultralytics.models.yolo.yoloe.val_pe_free import YOLOEPEFreeDetectValidator
    from ultralytics.nn.modules.head import YOLOEDetect

    actual_ids = []
    speed = {}

    class RecordedValidator(YOLOEPEFreeDetectValidator):
        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            actual_ids.extend(int(Path(path).stem) for path in batch["im_file"])

        def finalize_metrics(self):
            super().finalize_metrics()
            speed.update(self.speed)

    class NPUProfile(validator.Profile):
        def time(self):
            torch.npu.synchronize(device)
            return time.perf_counter()

    start = time.perf_counter()
    # Restrict CPU thread fanout during the one-time encoding.
    original_threads = torch.get_num_threads()
    torch.set_num_threads(min(8, original_threads))
    try:
        vocab_features, match_vectors = encode_text(text_weight, names, categories)
    finally:
        torch.set_num_threads(original_threads)
    text_seconds = time.perf_counter() - start

    with torch.inference_mode():
        unfused = YOLOE(str(unfused_weight)).eval().to(device)
        text_pe = unfused.model.model[-1].get_tpe(vocab_features.to(device).unsqueeze(0))
        with patch.object(unfused.model, "get_text_pe", return_value=text_pe):
            vocab = unfused.get_vocab(names)
        del unfused
        model = YOLOE(str(prompt_weight)).eval().to(device)
        model.set_vocab(vocab, names=names)
        head = model.model.model[-1]
        head.is_fused = True
        head.conf = float(protocol["score_threshold"])
        head.max_det = int(protocol["max_detections"])
        head.__class__ = YOLOEDetect
        with patch.object(validator, "select_device", return_value=device), patch.object(validator, "Profile", NPUProfile):
            model.val(
                data=str(data), batch=1, split="minival", rect=False, workers=0,
                max_det=head.max_det, single_cls=False, validator=RecordedValidator,
                project=str(project), name=name, exist_ok=True, save_json=True,
                device=str(device), half=False, plots=False,
            )
    return project / name / "predictions.json", actual_ids, speed, text_seconds, match_vectors


def map_categories(predictions, vectors, device):
    import torch

    start = time.perf_counter()
    with torch.inference_mode():
        tags, labels = (tensor.to(device) for tensor in vectors)
        category_ids = []
        for batch in tags.split(512):
            similarity = (100.0 * batch @ labels.T).softmax(dim=-1)
            category_ids.extend((similarity.topk(1).indices.flatten().cpu() + 1).tolist())
    mapped = [
        {**row, "category_id": category_ids[row["category_id"] - 1]}
        for row in predictions
    ]
    mapped.sort(key=lambda row: (row["image_id"], -row["score"]))
    return mapped, category_ids, time.perf_counter() - start
