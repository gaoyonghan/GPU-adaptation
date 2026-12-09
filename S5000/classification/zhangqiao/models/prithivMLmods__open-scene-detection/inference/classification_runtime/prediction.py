"""Backend prediction functions. Output order and scores follow native APIs."""

from .image_ops import mammogram_result, naflex_logits
from .model_output import logits as _logits


def predict_mammoscreen(self, images):
    return [mammogram_result(self, image) for image in images]


def predict_yolo(self, images):
    backend = self.backend
    kwargs = {"device": self.device if self.device.type == "musa" else str(self.device), "verbose": False}
    if backend == "remaining_yolo_detect":
        kwargs["imgsz"] = 1024
    outputs = self.model.predict(images, **kwargs)
    durations = [item.speed.get("inference") for item in outputs]
    if len(outputs) != len(images) or any((x is None or x < 0 for x in durations)):
        raise RuntimeError("Missing Ultralytics native forward timing")
    self.forward_timing.seconds += sum(durations) / 1000.0
    results = []
    for output in outputs:
        if backend == "remaining_yolo_classify":
            ranks = [int(i) for i in output.probs.top5]
            scores = [float(output.probs.data[i]) for i in ranks]
            first = int(output.probs.top1)
            pairs = [(first, float(output.probs.top1conf))] + [
                (i, v) for (i, v) in zip(ranks, scores) if i != first
            ]
            pairs = pairs[: min(5, len(self.labels))]
            results.append(
                self._result(
                    first,
                    output.probs.top1conf,
                    topk_ids=[i for (i, _) in pairs],
                    topk_scores=[v for (_, v) in pairs],
                )
            )
        elif output.boxes is None or len(output.boxes) == 0:
            results.append(self._result(-1, 0.0))
        else:
            best = int(output.boxes.conf.argmax().item())
            results.append(
                self._result(
                    output.boxes.cls[best].item(), output.boxes.conf[best].item()
                )
            )
    return results


def predict_tensorflow(self, images):
    torch = self.torch
    import numpy as np

    values = self.processor(images=images, return_tensors="np")["pixel_values"]
    with self.tf.device(self.tf_device):
        logits = self.tf_model(
            pixel_values=self.tf.convert_to_tensor(values), training=False
        ).logits
    return self._probability_results(torch.from_numpy(np.asarray(logits)))


def predict_onnx(self, images):
    import numpy as np

    values = self.processor(images=images, return_tensors="np")["pixel_values"]
    if self.session is None:
        inputs = self.torch.from_numpy(values).to(self.device)
        outputs = self.model(inputs).cpu().numpy()
    else:
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: values})[0]
    results = []
    for output in outputs:
        female_probability = float(output[1])
        predicted = int(female_probability >= 0.5)
        results.append(
            self._result(
                predicted,
                female_probability if predicted else 1.0 - female_probability,
                age=float(np.clip(np.rint(output[0]), 0, 100)),
                gender_score=female_probability,
            )
        )
    return results


def predict_naflex(self, images):
    return self._probability_results(naflex_logits(self, images))


def predict_torch(self, images):
    torch = self.torch
    backend = self.backend
    if getattr(self, "letterbox", False):
        from PIL import Image

        padded = []
        for image in images:
            scale = 768 / max(image.size)
            resized = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
            canvas = Image.new("RGB", (768, 768), (0, 0, 0))
            canvas.paste(
                resized, ((768 - resized.width) // 2, (768 - resized.height) // 2)
            )
            padded.append(canvas)
        images = padded
    if self.transform is not None:
        pixels = torch.stack([self.transform(image) for image in images]).to(
            self.device
        )
        if backend == "ahcd":
            output = self.model(tensor=pixels)
        elif backend in {"hf_folder", "nepa", "dima"}:
            output = self.model(
                **{self._option("hf_input_key", "pixel_values"): pixels}
            )
        elif backend.startswith("remaining_hf"):
            output = self.model(pixel_values=pixels)
        else:
            output = self.model(pixels)
    else:
        inputs = {
            key: value.to(self.device)
            for (key, value) in self.processor(
                images=images, return_tensors="pt"
            ).items()
        }
        if backend == "remaining_itsnotai":
            if hasattr(self.model, "beit"):
                features = self.model.beit(inputs["pixel_values"]).last_hidden_state[
                    :, 0
                ]
            elif hasattr(self.model, "vit"):
                features = self.model.vit(inputs["pixel_values"]).last_hidden_state[
                    :, 0
                ]
            else:
                raise RuntimeError("ItsNotAI backbone exposes neither beit nor vit")
            output = self.head(features)
        else:
            output = self.model(**inputs)
    logits = _logits(output)
    if backend == "remaining_imatag":
        values = logits[:, 0].float().cpu()
        return [
            self._result(
                int(v < 0), torch.sigmoid(v.abs()).item(), watermark_logit=float(v)
            )
            for v in values
        ]
    return self._probability_results(logits)
