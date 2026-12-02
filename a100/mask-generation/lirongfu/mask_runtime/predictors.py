"""Loaded image predictors shared by requests and benchmark iterators."""

from .imports import native_source_path


class SamPredictor:
    def __init__(self, runtime):
        from transformers import SamModel, SamProcessor

        self.runtime = runtime
        self.processor = SamProcessor.from_pretrained(
            runtime.model, local_files_only=True
        )
        self.model = (
            SamModel.from_pretrained(runtime.model, local_files_only=True)
            .to(runtime.args.device)
            .eval()
        )
        self.timer = runtime.forward_timing
        self.timer.watch(self.model, "get_image_embeddings")
        self.timer.watch(self.model)

    def image_embedding(self, image):
        inputs = self.processor(image, return_tensors="pt")
        embedding = self.model.get_image_embeddings(
            inputs["pixel_values"].to(self.runtime.args.device)
        )
        return inputs, embedding

    def points(self, inputs, embedding, points):
        import torch

        height, width = inputs["original_sizes"][0].tolist()
        new_height, new_width = inputs["reshaped_input_sizes"][0].tolist()
        coordinates = torch.tensor(
            [[[[x * new_width / width, y * new_height / height]] for x, y in points]],
            dtype=torch.float32,
            device=self.runtime.args.device,
        )
        labels = torch.ones(
            (1, len(points), 1), dtype=torch.int64, device=coordinates.device
        )
        output = self.model(
            image_embeddings=embedding,
            input_points=coordinates,
            input_labels=labels,
            multimask_output=True,
        )
        best = output.iou_scores[0].argmax(-1)
        chosen = output.pred_masks[
            0, torch.arange(len(points), device=coordinates.device), best
        ]
        return (
            self.processor.image_processor.post_process_masks(
                chosen[None, :, None],
                inputs["original_sizes"],
                inputs["reshaped_input_sizes"],
            )[0][:, 0]
            .cpu()
            .numpy()
        )

    def image(self, image, request):
        import torch

        medical = self.runtime.context.spec["backend"] == "medical"
        prompt = (
            {"input_points": [[request["point"]]], "input_labels": [[1]]}
            if request["kind"] == "image-point"
            else {"input_boxes": [[request["box"]]]}
        )
        inputs = self.processor(image, return_tensors="pt", **prompt)
        with torch.inference_mode():
            output = self.model(
                **{k: v.to(self.runtime.args.device) for k, v in inputs.items()},
                multimask_output=not medical,
            )
        masks = self.processor.image_processor.post_process_masks(
            output.pred_masks.cpu(),
            inputs["original_sizes"],
            inputs["reshaped_input_sizes"],
        )[0]
        candidate = 0 if medical else int(output.iou_scores.reshape(-1).argmax())
        return [masks.reshape(-1, image.height, image.width)[candidate].numpy()]


class FinegrainPredictor:
    def __init__(self, runtime, imports):
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code/refiners/src", "refiners"
            )
        )
        from refiners.solutions import BoxSegmenter

        self.model = BoxSegmenter(
            weights=runtime.model / "model.safetensors",
            device=runtime.args.device,
            margin=0.05,
        )
        runtime.forward_timing.watch(self.model.model)

    def box(self, image, box):
        return self.model(image, box_prompt=tuple(box))

    def image(self, image, request):
        import numpy as np

        return [np.asarray(self.box(image, request["box"])) >= 128]


class GoldPredictor:
    def __init__(self, runtime, imports):
        imports.enter_context(
            native_source_path(
                runtime.root / "_shared_test_resources/code/sam3", "sam3"
            )
        )
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = runtime.args.device
        model = build_sam3_image_model(
            checkpoint_path=str(runtime.model / "sam3.pt"),
            bpe_path=str(
                runtime.root
                / "_shared_test_resources/code/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
            ),
            load_from_HF=False,
            device=self.device,
        )
        for owner, name in (
            (model.backbone, "forward_image"),
            (model.backbone, "forward_text"),
            (model, "forward_grounding"),
        ):
            runtime.forward_timing.watch(owner, name)
        self.processor = Sam3Processor(
            model, confidence_threshold=0.3, device=self.device
        )

    def image(self, image, request):
        import torch

        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")
            ),
        ):
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(request["text"], state=state)
        return [
            x.reshape(image.height, image.width)
            for x in output["masks"].detach().cpu().numpy()
        ]


def load_image_predictor(runtime, imports):
    factories = {
        "sam_hf": lambda: SamPredictor(runtime),
        "medical": lambda: SamPredictor(runtime),
        "finegrain": lambda: FinegrainPredictor(runtime, imports),
        "gold": lambda: GoldPredictor(runtime, imports),
    }
    return factories[runtime.context.spec["backend"]]()
