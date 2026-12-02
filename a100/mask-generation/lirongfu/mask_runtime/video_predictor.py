"""Keep native video predictors loaded while resetting each video's state."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from .imports import native_source_path


class VideoPredictor:
    def __init__(self, runtime, imports):
        self.runtime = runtime
        self.spec = runtime.context.spec
        self.backend = self.spec["backend"]
        repo = runtime.root / "_shared_test_resources/code" / self.spec["repo"]
        self.repo = repo
        imports.enter_context(native_source_path(runtime.root))
        package = (
            "sam3"
            if self.backend == "sam31"
            else "inference"
            if self.backend == "sec"
            else "sam2"
        )
        imports.enter_context(native_source_path(repo, package))
        imports.enter_context(native_source_path(runtime.model))
        import _forward_native

        self.timer = _forward_native
        self.timer.configure(runtime.forward_journal.path)
        imports.callback(self.timer.TIMER.close)
        if self.backend == "sam31":
            path = runtime.model / "test_code/vos_point_prompt_eval.py"
        else:
            path = repo / (
                "vos_evaluation/vos_inference.py"
                if self.backend == "sec"
                else "tools/vos_inference.py"
            )
        spec = importlib.util.spec_from_file_location("_mask_video_runner", path)
        self.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.runner)
        self.predictor = self._load()

    def _load(self):
        if self.backend == "sam31":
            from sam3.model_builder import build_sam3_multiplex_video_predictor

            return build_sam3_multiplex_video_predictor(
                checkpoint_path=str(self.runtime.model / self.spec["checkpoint"]),
                use_fa3=False,
                compile=False,
                warm_up=False,
            )
        if self.backend == "sec":
            import torch
            import importlib
            import sys
            from types import ModuleType
            from transformers import AutoTokenizer

            # This upstream repository uses a top-level package named
            # ``inference``, which collides with several other model packages.
            # Bind that name to this model's bundled source tree. Hydra also
            # resolves its SAM2 configs through ``inference.sam2.configs``.
            sec_root = self.repo / "inference"
            for name, module in tuple(sys.modules.items()):
                if name == "inference" or name.startswith("inference."):
                    origin = getattr(module, "__file__", None)
                    if not origin or not Path(origin).resolve().is_relative_to(sec_root):
                        del sys.modules[name]
            sec_package = ModuleType("inference")
            sec_package.__path__ = [str(sec_root)]
            sec_package.__package__ = "inference"
            sys.modules["inference"] = sec_package
            SeCConfig = importlib.import_module(
                "inference.configuration_sec"
            ).SeCConfig
            SeCModel = importlib.import_module("inference.modeling_sec").SeCModel
            config = SeCConfig.from_pretrained(self.runtime.model)
            config.apply_postprocessing = False
            config.hydra_overrides_extra = ["++model.non_overlap_masks=false"]
            model = (
                SeCModel.from_pretrained(
                    self.runtime.model,
                    config=config,
                    torch_dtype=torch.bfloat16,
                    use_flash_attn=True,
                )
                .eval()
                .to("cuda")
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.runtime.model,
                trust_remote_code=True,
            )
            return model
        return self.runner.build_sam2_video_predictor(
            config_file=self.spec["config"],
            ckpt_path=str(self.runtime.model / self.spec["checkpoint"]),
            apply_postprocessing=False,
            hydra_overrides_extra=["++model.non_overlap_masks=true"],
        )

    def videos(self, frames, initial, videos, output):
        if self.backend == "sam31":
            return self.runner.run_videos(
                self.predictor,
                SimpleNamespace(
                    frames=frames,
                    annotations=initial,
                    output=output,
                    track_later_objects=False,
                    per_object_png=False,
                    score_threshold=0.5,
                ),
                videos,
            )
        for video in videos:
            arguments = dict(
                predictor=self.predictor,
                base_video_dir=str(frames),
                input_mask_dir=str(initial),
                output_mask_dir=str(output),
                video_name=video,
                score_thresh=0.0,
                use_all_masks=False,
                per_obj_png_file=self.backend == "sec",
            )
            if self.backend == "sec":
                self.runner.vos_separate_inference_per_object(
                    tokenizer=self.tokenizer, **arguments
                )
            else:
                self.runner.vos_inference(**arguments)
