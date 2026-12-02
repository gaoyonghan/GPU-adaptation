"""Regression tests without model weights, production data or GPU execution."""

import hashlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

OWNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWNER))
api = importlib.import_module("classification_runtime.api")
bundles = importlib.import_module("classification_runtime.bundles")
cli = importlib.import_module("classification_runtime.cli")
pipeline = importlib.import_module("classification_runtime.pipeline")
prediction = importlib.import_module("classification_runtime.prediction")
RuntimeBundle = importlib.import_module(
    "classification_runtime.checkpoint"
).RuntimeBundle
ModelContext = importlib.import_module("classification_runtime.context").ModelContext
require_device = importlib.import_module("classification_runtime.device").require_device
save_forward_timing = importlib.import_module(
    "classification_runtime.timing"
).save_forward_timing


def fixture(root):
    model = root / "classification/lirongfu/models/fixture"
    (model / "inference").mkdir(parents=True)
    (model / "inference/model.json").write_text('{"dataset_directory_aliases":{}}')
    (model / "inference/sources.json").write_text("{}")
    return ModelContext.from_model_dir(model, environment={})


def copy_evaluator(root):
    shutil.copyfile(
        OWNER.parent / "evaluate.py", root / "classification" / "evaluate.py"
    )


class Contracts(unittest.TestCase):
    def test_processor_loading_errors_are_not_replaced_by_guessed_preprocessing(self):
        from classification_runtime.huggingface import build_huggingface

        class Processor:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise PermissionError("processor configuration is unreadable")

        model = NS(config=NS(id2label={0: "zero"}, model_type="vit", image_size=384))
        transformers = NS(
            AutoImageProcessor=Processor,
            AutoModelForImageClassification=NS(from_pretrained=lambda *a, **k: model),
            SiglipImageProcessor=lambda **kwargs: NS(**kwargs),
        )
        predictor = NS(
            torch=None,
            model_dir=Path("unused"),
            backend="remaining_hf",
            runtime=NS(model_key="fixture__vit"),
        )
        with patch.dict(sys.modules, {"transformers": transformers}):
            with self.assertRaisesRegex(PermissionError, "unreadable"):
                build_huggingface(predictor)

    def test_native_preprocessor_is_retained_for_each_generic_hf_backend(self):
        from classification_runtime.huggingface import build_huggingface

        processor = object()
        model = NS(config=NS(id2label={0: "zero"}, model_type="vit", image_size=384))
        transformers = NS(
            AutoImageProcessor=NS(from_pretrained=lambda *a, **k: processor),
            AutoModelForImageClassification=NS(from_pretrained=lambda *a, **k: model),
        )
        with patch.dict(sys.modules, {"transformers": transformers}):
            for backend in ("remaining_hf", "remaining_imatag", "hf_folder"):
                predictor = NS(
                    torch=None,
                    model_dir=Path("unused"),
                    backend=backend,
                    runtime=NS(model_key="fixture__vit"),
                )
                build_huggingface(predictor)
                self.assertIs(predictor.processor, processor)
                self.assertIs(predictor.model, model)

    def test_scoring_calls_the_public_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context = fixture(root)
            copy_evaluator(root)
            writer = bundles.BundleWriter(
                context.MODEL_DIR,
                {"dataset_links": {"x": "../../Dataset/fixture"}},
                {0: "zero", 1: "one"},
                paths=context,
                run_id="count_loads",
            )
            writer.add(0, {"pred_id": 0}, 0, object())
            run = writer.finish(1)
            evaluator = bundles.load_evaluator(root)
            with (
                patch.object(bundles, "load_evaluator", return_value=evaluator),
                patch.object(
                    evaluator, "evaluate", wraps=evaluator.evaluate
                ) as evaluate,
            ):
                result = bundles.score_bundle(context.MODEL_DIR, run, paths=context)
            self.assertEqual(result["metrics"]["top1_accuracy"], 1.0)
            self.assertEqual(evaluate.call_count, 1)
            with (
                patch.object(sys, "argv", ["evaluate.py", "--run-dir", str(run)]),
                redirect_stdout(io.StringIO()),
            ):
                evaluator.main()
            summary = json.loads((run / "evaluation_summary.json").read_text())
            self.assertEqual(summary["results"][0]["bundle"], str(run))

    def test_all_models_in_one_process(self):
        contexts = [
            ModelContext.from_model_dir(model, environment={})
            for model in sorted((OWNER / "models").iterdir())
        ]
        self.assertEqual(len(contexts), 58)
        with (
            patch.object(
                api, "open_checkpoint", side_effect=lambda context, *a, **k: context
            ),
            patch.object(api, "Predictor", side_effect=lambda context, **k: context),
        ):
            predictors = [api.load_predictor(context) for context in contexts]
        for context, predictor in zip(contexts, predictors):
            self.assertIs(predictor, context)
            self.assertEqual(
                predictor.WEIGHTS_PATH, context.MODEL_DIR / "weights/best_model.pth"
            )
        self.assertEqual(
            inspect.signature(pipeline.run_dataset_inference)
            .parameters["batch_size"]
            .default,
            64,
        )
        self.assertNotIn("context", sys.modules)

    def test_aliases(self):
        for model, name in [
            ("prithivMLmods__Fashion-Mnist-SigLIP2", "fashion_mnist"),
            ("prithivMLmods__Mnist-Digits-SigLIP2", "mnist"),
            ("prithivMLmods__Trash-Net", "trashnet"),
        ]:
            context = ModelContext.from_model_dir(
                OWNER / "models" / model, environment={}
            )
            self.assertEqual(
                context.dataset_relative_path(name + "/part"), "_" + name + "/part"
            )
            with self.assertRaises(ValueError):
                context.dataset_relative_path(name + "/../escape")

    def test_unavailable_cuda_fails_before_checkpoint(self):
        torch = NS(
            device=lambda s: NS(type=s.split(":")[0], index=None),
            cuda=NS(is_available=lambda: False),
        )
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            require_device(torch, "cuda")
        from classification_runtime.predictor import Predictor

        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                Predictor(object(), device="cuda")

    def test_timing_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = fixture(Path(tmp))
            c.RESULT_DIR.mkdir()
            root = c.RESULT_DIR / "inference_time.json"
            root.write_text('{"fixture":{"sample_count":1000}}')
            original = root.read_bytes()
            for run, count in [("single", 1), ("limited", 8), ("export_only", 1000)]:
                save_forward_timing(c.MODEL_DIR, 0.1, count, paths=c, run_id=run)
                self.assertEqual(root.read_bytes(), original)
                self.assertTrue(
                    (c.RESULT_DIR / "runs" / run / "inference_time.json").exists()
                )
            save_forward_timing(
                c.MODEL_DIR, 12, 1000, paths=c, run_id="scored", publish_full=True
            )
            self.assertEqual(
                json.loads(root.read_text())["fixture"]["total_latency_s"], 12
            )

    def test_checkpoint_leaves_foreign_modules_and_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = fixture(Path(tmp))
            content = b"architecture"
            virtual = "fixture/config.txt"
            package = {
                "format": "classification-bundle-v1",
                "model_key": "fixture",
                "metadata": {"backend": "hf", "dataset_links": {}},
                "files": {virtual: content},
                "sha256": {virtual: hashlib.sha256(content).hexdigest()},
            }
            foreign = NS(__file__="/foreign/aim/__init__.py")
            environment = dict(os.environ)
            with patch.dict(
                sys.modules, {"torch": NS(load=lambda *a, **k: package), "aim": foreign}
            ):
                with RuntimeBundle(
                    c, {"model_key": "fixture"}, {}, require_data=False
                ) as runtime:
                    (runtime.root / "arch/aim").mkdir(parents=True)
                    (runtime.root / "arch/aim/__init__.py").write_text("")
                    with self.assertRaisesRegex(RuntimeError, "already loaded"):
                        runtime.add_import_path("arch")
                    runtime.verify()
                self.assertIs(sys.modules["aim"], foreign)
            self.assertEqual(dict(os.environ), environment)

    def test_export_and_score_are_separate_and_do_not_overwrite_full_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = fixture(root)
            c.RESULT_DIR.mkdir()
            old = c.RESULT_DIR / "inference_time.json"
            old.write_text('{"fixture":{"sample_count":1000}}')
            old_bytes = old.read_bytes()
            spec = {
                "model_key": "fixture",
                "data_spec": {"count": 2, "kind": "parquet"},
                "dataset_links": {"x": "../../Dataset/fixture"},
            }

            class Fake:
                runtime = NS(spec=spec)
                labels = {0: "zero", 1: "one"}
                forward_timing = NS(seconds=0.2)
                session = None
                device = "cpu"
                backend = "fixture"

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def predict_batch(self, images):
                    return [{"pred_id": 0, "topk_ids": [0, 1]} for _ in images]

                def predict(self, image):
                    return {"pred_id": 0}

            def samples(runtime, maximum):
                return iter([(0, object(), 0), (1, object(), 1)][: maximum or None])

            with (
                patch.object(pipeline, "load_predictor", return_value=Fake()),
                patch.object(pipeline, "iter_evaluation_samples", side_effect=samples),
            ):
                exported = pipeline.run_dataset_inference(
                    c, device="cpu", run_id="pure"
                )
                self.assertEqual(old.read_bytes(), old_bytes)
                self.assertTrue(
                    (root / exported["bundle"] / "predictions.json").is_file()
                )
                self.assertFalse((root / "classification/evaluate.py").exists())
                with patch.object(
                    pipeline, "score_bundle", side_effect=RuntimeError("score failed")
                ):
                    with self.assertRaisesRegex(RuntimeError, "score failed"):
                        pipeline.run_dataset_inference(
                            c, device="cpu", evaluate=True, run_id="failed"
                        )
                self.assertEqual(old.read_bytes(), old_bytes)
                copy_evaluator(root)
                scored = pipeline.run_dataset_inference(
                    c, device="cpu", evaluate=True, run_id="full"
                )
                self.assertEqual(scored["metrics"]["top1_accuracy"], 0.5)
                full = old.read_bytes()
                pipeline.run_dataset_inference(
                    c, device="cpu", maximum=1, evaluate=True, run_id="small"
                )
                self.assertEqual(old.read_bytes(), full)
                with patch.object(api, "load_predictor", return_value=Fake()):
                    cli.execute(
                        c,
                        cli.parser().parse_args(
                            ["--image", "x.png", "--device", "cpu"]
                        ),
                        "single",
                    )
                self.assertEqual(old.read_bytes(), full)
            info = json.loads((c.RESULT_DIR / "runs/full/execution.json").read_text())
            self.assertEqual(info["actual_device"], "cpu")
            self.assertFalse(list(root.rglob("*.png")))

    def test_missing_legacy_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = fixture(root)
            copy_evaluator(root)
            writer = bundles.BundleWriter(
                c.MODEL_DIR,
                {"dataset_links": {"x": "../../Dataset/fixture"}},
                {0: "zero", 1: "one"},
                paths=c,
                run_id="legacy",
            )
            writer.add(0, {"pred_id": 0}, 0, object())
            run = writer.finish(1)
            ann = json.loads((run / "annotations.json").read_text())
            ann["samples"][0]["image"] = "../../../_decoded_images/missing.png"
            (run / "annotations.json").write_text(json.dumps(ann))
            protocol = json.loads((run / "protocol.json").read_text())
            protocol["artifact_sha256"]["annotations.json"] = hashlib.sha256(
                (run / "annotations.json").read_bytes()
            ).hexdigest()
            (run / "protocol.json").write_text(json.dumps(protocol))
            self.assertEqual(
                bundles.score_bundle(c.MODEL_DIR, run, paths=c)["metrics"][
                    "top1_accuracy"
                ],
                1,
            )

    def test_onnx_postprocessing(self):
        import numpy as np

        c = NS(
            processor=lambda **kwargs: {"pixel_values": np.zeros((2, 1))},
            session=NS(
                get_inputs=lambda: [NS(name="x")],
                run=lambda *a: [np.array([[23.6, 0.8], [101.1, 0.1]])],
            ),
            _result=lambda label, score, **other: {
                "label": label,
                "score": score,
                **other,
            },
        )
        results = prediction.predict_onnx(c, [object(), object()])
        self.assertEqual([r["label"] for r in results], [1, 0])
        self.assertEqual([r["age"] for r in results], [24, 100])

    def test_each_prediction_backend_is_dispatched_independently(self):
        from PIL import Image

        from classification_runtime.predictor import Predictor

        expected = {
            "remaining_mammoscreen": "predict_mammoscreen",
            "remaining_yolo_classify": "predict_yolo",
            "remaining_yolo_detect": "predict_yolo",
            "remaining_tf": "predict_tensorflow",
            "remaining_tf_hf": "predict_tensorflow",
            "remaining_onnx_age_gender": "predict_onnx",
            "hf_parquet": "predict_torch",
            "hf_folder": "predict_torch",
            "nepa": "predict_torch",
            "ahcd": "predict_torch",
            "dima": "predict_torch",
            "mambavision": "predict_torch",
            "remaining_itsnotai": "predict_torch",
            "remaining_imatag": "predict_torch",
            "timm": "predict_torch",
        }
        image = Image.new("RGB", (2, 2))
        with ExitStack() as stack:
            spies = {
                name: stack.enter_context(
                    patch.object(prediction, name, return_value=name)
                )
                for name in {*expected.values(), "predict_naflex"}
            }
            for backend, function in expected.items():
                classifier = Predictor.__new__(Predictor)
                classifier.runtime = NS(_temporary=True)
                classifier.torch = NS(inference_mode=nullcontext)
                classifier.backend = backend
                classifier.naflex = False
                self.assertEqual(classifier.predict_batch([image]), function)
                self.assertIs(spies[function].call_args.args[0], classifier)
            classifier.naflex = True
            self.assertEqual(classifier.predict_batch([image]), "predict_naflex")

    def test_yolo_class_order_and_native_timing(self):
        class Scores:
            def __getitem__(self, index):
                return {0: 0.2, 1: 0.8}[index]

        output = NS(
            probs=NS(top5=[1, 0], top1=1, top1conf=0.8, data=Scores()),
            speed={"inference": 12.5},
        )
        called = {}

        def predict(images, **kwargs):
            called.update(kwargs)
            return [output]

        context = NS(
            backend="remaining_yolo_classify",
            model=NS(predict=predict),
            device="cuda:1",
            labels={0: "zero", 1: "one"},
            forward_timing=NS(seconds=0),
            _result=lambda label, score, **other: {
                "label": label,
                "score": score,
                **other,
            },
        )
        result = prediction.predict_yolo(context, [object()])
        self.assertEqual(result[0]["topk_ids"], [1, 0])
        self.assertEqual(called["device"], "cuda:1")
        self.assertEqual(context.forward_timing.seconds, 0.0125)

    def test_all_independent_builder_routes(self):
        from classification_runtime import builders
        from classification_runtime.predictor import Predictor

        routes = {
            "remaining_tf": "build_tensorflow",
            "remaining_tf_hf": "build_tensorflow",
            "remaining_yolo_classify": "build_yolo",
            "remaining_yolo_detect": "build_yolo",
            "remaining_onnx_age_gender": "build_onnx_age_gender",
            "remaining_infobay": "build_infobay",
            "dima": "build_dima",
            "sumsub": "build_sumsub",
            "aim": "build_aim",
            "lsnet": "build_lsnet",
            "timm": "build_timm",
            "nepa": "build_nepa",
            "remaining_mammoscreen": "build_mammoscreen",
        }
        with ExitStack() as stack:
            mocks = {
                name: stack.enter_context(patch.object(builders, name))
                for name in set(routes.values())
            }
            for backend, function in routes.items():
                classifier = Predictor.__new__(Predictor)
                classifier.backend = backend
                classifier._build()
                self.assertIs(mocks[function].call_args.args[0], classifier)

    def test_launcher_records_actual_device_from_execution(self):
        from classification_runtime import launcher

        with tempfile.TemporaryDirectory() as tmp:
            context = fixture(Path(tmp))

            def execute(context, args, run_id):
                output = context.RESULT_DIR / "runs" / run_id / "execution.json"
                output.write_text(
                    json.dumps({"requested_device": "cuda", "actual_device": "cuda:0"})
                )
                return {"state": "inferred"}

            with patch.object(launcher.cli, "execute", side_effect=execute):
                self.assertEqual(
                    launcher.main(context.MODEL_DIR, ["--device", "cuda"]), 0
                )
            status = json.loads(
                next((context.RESULT_DIR / "runs").glob("*/status.json")).read_text()
            )
            self.assertEqual(status["execution"]["actual_device"], "cuda:0")
            self.assertEqual(status["state"], "inferred")

    def test_launcher_records_failure_traceback(self):
        from classification_runtime import launcher

        with tempfile.TemporaryDirectory() as tmp:
            context = fixture(Path(tmp))
            with patch.object(
                launcher.cli, "execute", side_effect=RuntimeError("fixture failure")
            ):
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    launcher.main(context.MODEL_DIR, ["--device", "cpu"])
            run = next((context.RESULT_DIR / "runs").iterdir())
            self.assertIn(
                "RuntimeError: fixture failure", (run / "stdout.log").read_text()
            )
            self.assertEqual(
                json.loads((run / "status.json").read_text())["state"], "failed"
            )

    def test_all_cli_help(self):
        for model in sorted((OWNER / "models").iterdir()):
            p = subprocess.run(
                [sys.executable, "-B", str(model / "inference.py"), "--help"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd="/tmp",
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("--evaluate", p.stdout)
        self.assertEqual(cli.parser().parse_args([]).batch_size, 64)


if __name__ == "__main__":
    unittest.main()
