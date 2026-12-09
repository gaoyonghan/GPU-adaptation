"""Classifier lifetime and backend dispatch."""

from . import builders, prediction
from .device import require_device
from .huggingface import build_huggingface
from .model_output import image as _image
from .timing import ForwardTiming


class Predictor:
    """Context-managed classifier. ``predict_batch`` retains model label IDs."""

    def __init__(self, runtime, device="cuda"):
        import torch

        # Reject an unavailable accelerator before unpacking a multi-GB bundle.
        selected_device = require_device(torch, device)
        self.runtime = runtime
        self.runtime.__enter__()
        self.model = self.processor = self.transform = self.head = self.crop_model = (
            None
        )
        self.session = None
        try:
            self.torch = torch
            self.device = selected_device
            self.spec = self.runtime.spec
            self.options = self.spec.get("options", {})
            backend = self.spec["backend"]
            aliases = {
                "tf_hf": "remaining_tf",
                "imatag": "remaining_imatag",
                "itsnotai": "remaining_itsnotai",
                "infobay": "remaining_infobay",
                "yolo_classify": "remaining_yolo_classify",
                "yolo_detect": "remaining_yolo_detect",
                "mammoscreen": "remaining_mammoscreen",
                "onnx_age_gender": "remaining_onnx_age_gender",
                "arabichar": "ahcd",
            }
            if backend == "hf":
                backend = (
                    "remaining_hf"
                    if self.spec.get("entry")
                    else "hf_folder"
                    if self.options.get("data_format") == "imagefolder"
                    else "hf_parquet"
                )
            self.backend = aliases.get(backend, backend)
            if self.device.type == "musa":
                backend_map = {"remaining_tf": "remaining_tf_musa", "remaining_tf_hf": "remaining_tf_musa",
                               "remaining_onnx_age_gender": "remaining_onnx_age_gender_musa"}
                self.backend = backend_map.get(self.backend, self.backend)
            self.model_dir = self.runtime.model_dir
            self.labels = {}
            self._build()
            if (
                self.model is not None
                and hasattr(self.model, "eval")
                and (not self.backend.startswith("remaining_yolo"))
            ):
                self.model.to(self.device).eval()
            self._install_forward_timing()
        except BaseException:
            self.close()
            raise

    def _install_forward_timing(self):
        self.forward_timing = ForwardTiming(self.device)
        if self.backend in {"remaining_tf", "remaining_tf_hf"}:
            from tensorflow.python.eager import context

            self.forward_timing._sync = context.context().sync_executors
            self.forward_timing.watch(self.tf_model, "call")
        elif self.backend == "remaining_onnx_age_gender":
            self.forward_timing = ForwardTiming("cpu")
            self.forward_timing.watch(self.session, "run")
        elif self.backend.startswith("remaining_yolo"):
            pass
        elif self.backend == "remaining_mammoscreen":
            self.forward_timing.watch(self.crop_model)
            for index in range(self.model.num_models):
                self.forward_timing.watch(getattr(self.model, f"net{index}"))
        else:
            self.forward_timing.watch(self.model)
            if self.backend == "remaining_itsnotai":
                self.forward_timing.watch(
                    self.model.beit if hasattr(self.model, "beit") else self.model.vit
                )
                self.forward_timing.watch(self.head)

    def _option(self, name, default=None):
        return self.options.get(name, self.spec.get(name, default))

    def _result(self, label_id, score, **extra):
        label_id = int(label_id)
        return {
            "pred_id": label_id,
            "top1_id": label_id,
            "label": self.labels.get(
                label_id, "NO_DETECTION" if label_id == -1 else str(label_id)
            ),
            "score": float(score),
            **extra,
        }

    def _probability_results(self, logits):
        probabilities = logits.float().softmax(-1)
        (confidence, indices) = probabilities.max(-1)
        count = probabilities.shape[-1]
        for index in range(count):
            self.labels.setdefault(index, str(index))
        (scores, ranks) = probabilities.topk(min(5, count), dim=-1)
        results = []
        for winner, score, ranking, values in zip(
            indices.cpu().tolist(),
            confidence.cpu().tolist(),
            ranks.cpu().tolist(),
            scores.cpu().tolist(),
        ):
            rest = [(i, v) for (i, v) in zip(ranking, values) if i != winner]
            pairs = [(winner, score), *rest][: min(5, count)]
            results.append(
                self._result(
                    winner,
                    score,
                    topk_ids=[i for (i, _) in pairs],
                    topk_scores=[v for (_, v) in pairs],
                )
            )
        return results

    def predict(self, image):
        return self.predict_batch([image])[0]

    def close(self):
        if hasattr(self, "forward_timing"):
            self.forward_timing.close()
        self.model = self.processor = self.transform = self.head = self.crop_model = (
            self.session
        ) = None
        if hasattr(self, "tf_model"):
            self.tf_model = None
        self.runtime.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _build(self):
        function = {
            "remaining_tf": builders.build_tensorflow,
            "remaining_tf_musa": builders.build_converted_vit,
            "remaining_onnx_age_gender_musa": builders.build_converted_age_gender,
            "remaining_tf_hf": builders.build_tensorflow,
            "remaining_yolo_classify": builders.build_yolo,
            "remaining_yolo_detect": builders.build_yolo,
            "remaining_onnx_age_gender": builders.build_onnx_age_gender,
            "remaining_infobay": builders.build_infobay,
            "dima": builders.build_dima,
            "sumsub": builders.build_sumsub,
            "aim": builders.build_aim,
            "lsnet": builders.build_lsnet,
            "timm": builders.build_timm,
            "nepa": builders.build_nepa,
            "remaining_mammoscreen": builders.build_mammoscreen,
        }.get(self.backend, build_huggingface)
        function(self)

    def predict_batch(self, images):
        if self.runtime._temporary is None:
            raise RuntimeError("This predictor is closed")
        if not images:
            return []
        with self.torch.inference_mode():
            if self.backend == "remaining_mammoscreen":
                return prediction.predict_mammoscreen(self, images)
            images = [_image(value).convert("RGB") for value in images]
            function = {
                "remaining_yolo_classify": prediction.predict_yolo,
                "remaining_yolo_detect": prediction.predict_yolo,
                "remaining_tf": prediction.predict_tensorflow,
                "remaining_tf_hf": prediction.predict_tensorflow,
                "remaining_onnx_age_gender": prediction.predict_onnx,
                "remaining_onnx_age_gender_musa": prediction.predict_onnx,
            }.get(self.backend, prediction.predict_torch)
            if self.backend == "timm" and self.naflex:
                function = prediction.predict_naflex
            return function(self, images)
