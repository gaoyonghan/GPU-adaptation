"""Regression tests with simulated models and temporary prediction packages."""

import ast
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from PIL import Image

OWNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWNER))
from mask_runtime.api import (
    CAPABILITIES,
    RequestSession,
    native_source_path,
    validate_request,
    video_predictions,
)
from mask_runtime.batching import PROMPT_BATCH_BACKENDS, batching_description
from mask_runtime.checkpoint import Runtime
from mask_runtime.cli import parse_args
from mask_runtime.context import ModelContext
from mask_runtime.device import validate_device
from mask_runtime.falcon_predict import predict_samples
from mask_runtime.journal import ForwardJournal
from mask_runtime.launcher import Tee
from mask_runtime.pipeline import export_predictions


def load(path):
    spec = importlib.util.spec_from_file_location("_fixture_eval", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mask-contract-")
        self.root = Path(self.temp.name)
        self.model = self.root / "mask-generation/lirongfu/models/test_model"
        (self.model / "inference").mkdir(parents=True)
        self.spec = {
            "key": "test_model",
            "backend": "sam_hf",
            "dataset": "fixture",
            "count": 1,
            "batch_size": 32,
            "batch_policy": "project_prompt_batch",
            "data_revision": "v1",
            "data_identity_files": ["annotations.json"],
        }
        (self.model / "inference/config.json").write_text(json.dumps(self.spec))
        (self.model / "inference/sources.json").write_text("{}")
        self.data = self.root / "dataset/fixture"
        self.data.mkdir(parents=True)
        (self.data / "annotations.json").write_text("{}")
        self.context = ModelContext(self.model)
        self.context.runtime_dir.mkdir()
        (self.context.runtime_dir / "shared.py").write_text("VALUE=1\n")
        self.args = parse_args(self.context, [])
        self.args.run_id = "case"
        self.result = self.model / "result"
        self.result.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def test_fixed_device_rejected_before_loading_any_weights(self):
        for backend in ("video", "sam31", "sec", "falcon"):
            context = NS(spec={"backend": backend})
            for device in ("cpu", "cuda:1"):
                with self.subTest(backend=backend, device=device):
                    with patch("mask_runtime.checkpoint.Runtime") as runtime:
                        with self.assertRaisesRegex(ValueError, "first visible CUDA"):
                            with RequestSession(context, NS(device=device)):
                                self.fail("Unsupported device must be rejected")
                        runtime.assert_not_called()
        with self.assertRaises(ValueError):
            validate_device({"backend": "gold"}, "cpu", full_benchmark=True)

    def test_all_model_request_sessions_load_once_for_two_requests(self):
        image = self.root / "request.jpg"
        Image.new("RGB", (4, 4)).save(image)
        frames, initial = self.root / "frames", self.root / "initial"
        (frames / "video").mkdir(parents=True)
        (initial / "video").mkdir(parents=True)
        loaded = []

        class FakeRuntime:
            def __init__(self, args, context, *, require_data):
                self.args, self.context, self.work = args, context, args.work_dir
                self.result = self.work / "predictions"
                self.result.mkdir(parents=True)
                self.forward_timing = NS(seconds=0.0, close=lambda: None)
                self.require_data = require_data

            def unpack(self):
                loaded.append(self.context.spec["key"])
                assert not self.require_data
                return self

        class FakePredictor:
            def __init__(self, runtime):
                self.runtime = runtime
                self.calls = 0
                self.timer = NS(TIMER=NS(close=lambda: None), JOURNAL=NS(units={}))
                self.timer.configure = lambda path: setattr(
                    self.timer, "JOURNAL", NS(units={})
                )

            def image(self, image, request):
                self.calls += 1
                self.runtime.forward_timing.seconds = 0.01
                return [np.ones((4, 4), dtype=bool)]

            def videos(self, frames, initial, videos, output):
                self.calls += 1
                for video in videos:
                    folder = output / video
                    if self.runtime.context.spec["backend"] == "sec":
                        folder /= "001"
                    folder.mkdir(parents=True)
                    Image.fromarray(np.ones((4, 4), dtype=np.uint8)).save(
                        folder / "00001.png"
                    )
                    self.timer.JOURNAL.units["video:" + video] = {
                        "total_latency_s": 0.01,
                        "sample_count": 1,
                    }

        for model in (OWNER / "models").iterdir():
            spec = json.loads((model / "inference/config.json").read_text())
            context = NS(spec=spec, paths=NS(project_path=lambda value: Path(value)))
            kind = CAPABILITIES[spec["backend"]][0]
            request = {
                "kind": kind,
                "image": str(image),
                "point": [1, 1],
                "box": [0, 0, 4, 4],
                "text": "object",
                "frames_dir": str(frames),
                "initial_masks_dir": str(initial),
            }
            with self.subTest(model=model.name):
                with (
                    patch("mask_runtime.checkpoint.Runtime", FakeRuntime),
                    patch(
                        "mask_runtime.api.create_predictor",
                        side_effect=lambda runtime, imports: FakePredictor(runtime),
                    ),
                    patch("mask_runtime.api.validate_request", wraps=validate_request),
                    patch("mask_runtime.device.validate_device"),
                ):
                    with RequestSession(context, NS(device="cuda")) as session:
                        first, second = (
                            session.predict(request),
                            session.predict(request),
                        )
                        self.assertEqual(first, second)
                        self.assertEqual(session.predictor.calls, 2)
                    self.assertEqual(loaded.count(model.name), 1)

    def test_pytorch_oom_is_not_retried_with_another_batch(self):
        from contextlib import nullcontext

        from mask_runtime.backends.points import run_points
        from mask_runtime.timing import ForwardTiming

        image = self.root / "point.jpg"
        Image.new("RGB", (4, 4)).save(image)
        args = NS(device="cpu", batch_size=2, max_samples=0)
        runtime = NS(
            context=NS(spec={"backend": "sam_hf", "dataset": "fixture", "count": 2}),
            data={"fixture": self.root},
            result=self.result,
            forward_timing=ForwardTiming("cpu"),
        )
        calls = []

        class OutOfMemory(RuntimeError):
            pass

        class Predictor:
            def __init__(self, runtime):
                pass

            def image_embedding(self, image):
                return {}, object()

            def points(self, inputs, embedding, points):
                calls.append(points)
                raise OutOfMemory("fixture memory pressure")

        group = [
            {"sample_id": str(i), "image": image.name, "point": [i, i], "original": {}}
            for i in range(2)
        ]
        with (
            patch.dict(
                sys.modules,
                {"torch": NS(inference_mode=nullcontext, OutOfMemoryError=OutOfMemory)},
            ),
            patch("mask_runtime.predictors.SamPredictor", Predictor),
            patch("mask_runtime.backends.points.point_groups", return_value=[group]),
        ):
            with self.assertRaises(OutOfMemory):
                run_points(runtime, args, NS())
        self.assertEqual(calls, [[[0, 0], [1, 1]]])

    def test_node_bridge_keeps_one_child_across_requests_and_errors(self):
        from mask_runtime.node_predictor import NodePredictor

        worker = """
import json,sys
for line in sys.stdin:
    request=json.loads(line)
    print('native diagnostic', file=sys.stderr, flush=True)
    response={'id':request['id'],'ok':request['id']!=2}
    if not response['ok']: response['error']='fixture failure'
    print(json.dumps(response),flush=True)
"""
        runtime = NS(
            model=self.root / "onnx",
            context=NS(node_source="// fixture", spec={"backend": "slim_onnx"}),
            args=NS(device="cpu"),
        )
        real_popen = subprocess.Popen
        children = []

        def launch(command, **kwargs):
            self.assertIn("--worker", command)
            child = real_popen([sys.executable, "-u", "-c", worker], **kwargs)
            children.append(child)
            return child

        log = io.StringIO()
        with (
            patch("mask_runtime.node_predictor.shutil.which", return_value="node"),
            patch(
                "mask_runtime.node_predictor.subprocess.check_output", return_value="20"
            ),
            patch("mask_runtime.node_predictor.subprocess.Popen", side_effect=launch),
            contextlib.redirect_stderr(log),
        ):
            predictor = NodePredictor(runtime)
            try:
                predictor.infer(self.root, "manifest", "output", 32)
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    predictor.infer(self.root, "manifest", "output", 32)
                predictor.infer(self.root, "manifest", "output", 32)
            finally:
                predictor.close()
        self.assertEqual(len(children), 1)
        self.assertEqual(log.getvalue().count("native diagnostic"), 3)
        self.assertEqual(children[0].returncode, 0)

    def test_node_cleanup_after_child_exits_before_receiving_request(self):
        from mask_runtime.node_predictor import NodePredictor

        predictor = NodePredictor.__new__(NodePredictor)
        predictor.sequence = 0
        predictor.child = subprocess.Popen(
            [sys.executable, "-c", "pass"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        predictor.child.wait()
        predictor.log = NS(join=lambda: None)
        with self.assertRaises(BrokenPipeError):
            predictor.infer("data", "manifest", "output", 1)
        predictor.close()
        self.assertTrue(predictor.child.stdout.closed)
        self.assertTrue(predictor.child.stderr.closed)

    def test_node_image_ipc_files_removed_on_success_and_failure(self):
        from mask_runtime.node_predictor import NodePredictor

        predictor = NodePredictor.__new__(NodePredictor)
        predictor.sequence = 0
        predictor.runtime = NS(
            context=NS(paths=NS(project_path=lambda path: Path(path))),
            work=self.root,
            result=self.result,
            forward_timing=NS(seconds=0.0),
        )
        request = {"image": str(self.root / "sample.jpg"), "point": [1, 1]}

        def infer(dataset, manifest, output, size):
            predictor.sequence += 1
            output.write_text(
                json.dumps({"prediction": {"rle": "fixture"}, "forward_latency_s": 0.1})
            )
            if predictor.sequence == 2:
                raise RuntimeError("fixture request failure")

        predictor.infer = infer
        self.assertEqual(predictor.image(None, request), [{"rle": "fixture"}])
        with self.assertRaisesRegex(RuntimeError, "fixture request failure"):
            predictor.image(None, request)
        self.assertFalse((self.root / "request.jsonl").exists())
        self.assertFalse(list(self.result.glob("request_*.jsonl")))

    def test_batch_cli_and_records_match_backend_execution(self):
        for model in (OWNER / "models").iterdir():
            context = ModelContext(model)
            spec = context.spec
            args = parse_args(context, [])
            record = batching_description(spec, args)
            with self.subTest(model=model.name):
                if spec["backend"] in PROMPT_BATCH_BACKENDS:
                    changed = parse_args(context, ["--batch-size", "64"])
                    self.assertEqual(
                        batching_description(spec, changed)["prompt_batch_size"], 64
                    )
                else:
                    self.assertNotIn("batch_size", spec)
                    with (
                        contextlib.redirect_stderr(io.StringIO()),
                        self.assertRaises(SystemExit),
                    ):
                        parse_args(context, ["--batch-size", "64"])
                    self.assertIsNone(args.batch_size)
                if spec["backend"] == "falcon":
                    self.assertEqual(
                        record["max_concurrent_sequences"],
                        spec["execution_profile"]["engine"]["max_batch_size"],
                    )
                if spec["backend"] == "gold":
                    self.assertEqual(record["strategy"], "native_gold_config")
                    self.assertEqual(len(record["config_files"]), 7)
                    args.request = True
                    self.assertEqual(
                        batching_description(spec, args)["query_batch_size"], 1
                    )

    def test_video_request_does_not_reuse_previous_skipped_video_timing(self):
        from mask_runtime.timing import TimingJournal

        frames, initial = self.root / "frames", self.root / "initial"
        (frames / "sample").mkdir(parents=True)
        (initial / "sample").mkdir(parents=True)
        session = RequestSession(
            NS(
                spec={"key": "test", "backend": "sam31"},
                paths=NS(project_path=lambda value: Path(value)),
            ),
            NS(),
        )
        timer = NS(JOURNAL=TimingJournal(self.root / "initial_timing.json"))
        timer.configure = lambda path: setattr(timer, "JOURNAL", TimingJournal(path))
        calls = []

        def videos(frames, initial, names, output):
            calls.append(names)
            if len(calls) == 1:
                folder = output / "sample"
                folder.mkdir()
                Image.fromarray(np.ones((4, 4), dtype=np.uint8)).save(
                    folder / "00000.png"
                )
                timer.JOURNAL.put("video:sample", 0.6, 2)

        session.runtime = NS(result=self.result)
        session.predictor = NS(videos=videos, timer=timer)
        request = {"frames_dir": str(frames), "initial_masks_dir": str(initial)}
        self.assertEqual(session._video(request)["sample_count"], 2)
        with self.assertRaisesRegex(RuntimeError, "sample"):
            session._video(request)

    def test_native_imports_are_released_between_temporary_model_sessions(self):
        import importlib

        from mask_runtime.imports import native_source_path

        unrelated = NS(__file__="/outside/model.py")
        first, second = self.root / "first", self.root / "second"
        first.mkdir()
        second.mkdir()
        for directory, value in ((first, 1), (second, 2)):
            (directory / "_mask_owned_fixture.py").write_text(f"VALUE = {value}\n")
        with patch.dict(sys.modules, {"_unrelated_fixture": unrelated}):
            for directory, value in ((first, 1), (second, 2)):
                with native_source_path(directory, "_mask_owned_fixture"):
                    module = importlib.import_module("_mask_owned_fixture")
                    self.assertEqual(module.VALUE, value)
                self.assertNotIn("_mask_owned_fixture", sys.modules)
                self.assertIs(sys.modules["_unrelated_fixture"], unrelated)

    def test_native_timer_reuses_common_implementation(self):
        from mask_runtime import forward_native, timing

        self.assertIs(forward_native.ForwardTiming, timing.ForwardTiming)
        self.assertIs(forward_native.TimingJournal, timing.TimingJournal)
        self.assertFalse(hasattr(forward_native, "save_forward_timing"))

    def test_sam31_resident_video_loop_preserves_original_computation(self):
        def video_loop(path):
            return next(
                node
                for node in ast.walk(ast.parse(path.read_text()))
                if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name)
                and node.target.id == "video"
            )

        class WithoutTiming(ast.NodeTransformer):
            def visit_Expr(self, node):
                value = node.value
                if (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Attribute)
                    and isinstance(value.func.value, ast.Name)
                    and value.func.value.id == "_ftn"
                ):
                    return None
                return self.generic_visit(node)

        original = OWNER / "maintained_sources/sam31/vos_point_prompt_eval.py"
        resident = (
            OWNER
            / "maintained_sources/timing_adapters/sam31/58f2cd013174/vos_point_prompt_eval.py"
        )
        self.assertEqual(
            ast.dump(
                WithoutTiming().visit(video_loop(original)), include_attributes=False
            ),
            ast.dump(
                WithoutTiming().visit(video_loop(resident)), include_attributes=False
            ),
        )

    def test_context_isolation_and_single_config(self):
        second = self.model.with_name("other")
        shutil.copytree(self.model, second)
        spec = {**self.spec, "key": "other", "batch_size": 8}
        (second / "inference/config.json").write_text(json.dumps(spec))
        other = ModelContext(second)
        self.assertNotEqual(self.context.paths.WEIGHTS_PATH, other.paths.WEIGHTS_PATH)
        self.assertEqual(parse_args(self.context, []).batch_size, 32)
        self.assertEqual(parse_args(other, []).batch_size, 8)
        self.assertFalse((self.model / "inference/model_spec.json").exists())

    def test_fingerprint_covers_actual_dependencies_and_data(self):
        def fingerprint():
            return self.context.execution_identity(self.args, "weight-hash")

        previous = fingerprint()
        for filename in ("shared.py", "inference.mjs", "forward_native.py"):
            (self.context.runtime_dir / filename).write_text("changed=2\n")
            updated = fingerprint()
            self.assertNotEqual(previous, updated)
            previous = updated
        source = self.context.owner_dir / "sources/native.py"
        source.parent.mkdir()
        source.write_text("x=1\n")
        (self.model / "inference/sources.json").write_text(
            json.dumps({"native.py": "sources/native.py"})
        )
        previous = fingerprint()
        source.write_text("x=2\n")
        self.assertNotEqual(previous, fingerprint())
        previous = fingerprint()
        (self.data / "annotations.json").write_text('{"updated":true}')
        self.assertNotEqual(previous, fingerprint())

    def test_partial_timing_cannot_overwrite_full(self):
        root_file = self.result / "inference_time.json"
        root_file.write_text('{"keep":"full"}')
        self.args.max_samples = 1
        journal = ForwardJournal(self.root / "journal.json", self.context, self.args)
        journal.put("one", 0.1, 1)
        journal.publish(expected=1)
        self.assertEqual(root_file.read_text(), '{"keep":"full"}')
        self.assertTrue((self.result / "runs/case/inference_time.json").is_file())

    def test_native_child_output_reaches_model_log_and_preserves_errors(self):
        runtime = Runtime.__new__(Runtime)
        terminal, log = io.StringIO(), io.StringIO()
        command = [
            sys.executable,
            "-c",
            "import os,sys; print(os.getcwd()); "
            "print(os.environ['MASK_LOG_FIXTURE']); "
            "print('native error detail', file=sys.stderr); sys.exit(7)",
        ]
        with contextlib.redirect_stdout(Tee(terminal, log)):
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                runtime.run_command(
                    command,
                    cwd=self.root,
                    env={**os.environ, "MASK_LOG_FIXTURE": "native progress"},
                )
        self.assertEqual(raised.exception.returncode, 7)
        self.assertEqual(raised.exception.cmd, command)
        self.assertEqual(log.getvalue(), terminal.getvalue())
        for expected in (str(self.root), "native progress", "native error detail"):
            self.assertIn(expected, log.getvalue())

    def test_service_worker_keeps_native_logs_out_of_json_response(self):
        # Run the real service worker entry with a fake predictor that starts a
        # diagnostic child. This exercises OS stdout, not only StringIO routing.
        script = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
from mask_runtime import api
from mask_runtime.checkpoint import Runtime
class Predictor:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def predict(self, request):
        Runtime.__new__(Runtime).run_command([
            sys.executable, '-c',
            "import sys; print('native progress'); print('native warning', file=sys.stderr)"
        ])
        return {'fixture': True}
api.open_predictor = lambda *args, **kwargs: Predictor()
service = sys.argv[1] + '/serve.py'
sys.argv = [service, '--model', 'fixture', '--device', 'cpu']
runpy.run_path(service, run_name='__main__')
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(OWNER)],
            input='{"kind":"image-point"}',
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(json.loads(result.stdout)["prediction"], {"fixture": True})
        self.assertIn("native progress", result.stderr)
        self.assertIn("native warning", result.stderr)

    def test_resume_identity_changes_with_execution_environment(self):
        with patch(
            "mask_runtime.context.environment_identity",
            return_value={"torch": "v1", "gpu": "A"},
        ):
            previous = self.context.execution_identity(self.args, "weights")
        with patch(
            "mask_runtime.context.environment_identity",
            return_value={"torch": "v2", "gpu": "A"},
        ):
            self.assertNotEqual(
                previous, self.context.execution_identity(self.args, "weights")
            )
        with patch(
            "mask_runtime.context.environment_identity",
            return_value={"torch": "v1", "gpu": "B"},
        ):
            self.assertNotEqual(
                previous, self.context.execution_identity(self.args, "weights")
            )

    def test_native_import_path_restored_and_cross_model_import_rejected(self):
        before = list(sys.path)
        with native_source_path(self.root, "_mask_native_fixture"):
            self.assertEqual(sys.path[0], str(self.root))
        self.assertEqual(sys.path, before)
        with patch.dict(
            sys.modules, {"_mask_native_fixture": NS(__file__="/tmp/old/native.py")}
        ):
            with self.assertRaisesRegex(RuntimeError, "separate worker"):
                with native_source_path(self.root, "_mask_native_fixture"):
                    self.fail("A stale native package must not be reused")
        self.assertEqual(sys.path, before)

    def test_video_api_preserves_object_ids_for_both_layouts(self):
        from pycocotools import mask as mask_api

        output = self.root / "video_predictions"
        for object_id, value in ((3, 255), (7, 1)):
            directory = output / "video" / f"{object_id:03d}"
            directory.mkdir(parents=True)
            Image.fromarray(np.array([[value, 0], [0, value]], dtype=np.uint8)).save(
                directory / "00001.png"
            )
        frames = video_predictions(output, per_object=True)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["frame"], "video/00001.png")
        self.assertEqual(set(frames[0]["objects"]), {"3", "7"})
        self.assertEqual(int(mask_api.decode(frames[0]["objects"]["3"]).sum()), 2)
        palette = self.root / "palette/video"
        palette.mkdir(parents=True)
        Image.fromarray(np.array([[3, 0], [0, 7]], dtype=np.uint8)).save(
            palette / "00001.png"
        )
        self.assertEqual(
            set(video_predictions(palette.parent)[0]["objects"]), {"3", "7"}
        )

    def test_failed_score_does_not_publish_full_timing(self):
        root_file = self.result / "inference_time.json"
        root_file.write_text('{"keep":"full"}')
        journal = ForwardJournal(self.root / "journal.json", self.context, self.args)
        journal.put("one", 0.1, 1)
        runtime = NS(
            context=self.context,
            timing_complete=True,
            forward_journal=journal,
            expected_timing_count=1,
        )
        self.args.evaluate = True
        # A missing evaluator fails after export, and must not replace the root timing.
        mask = np.ones((2, 2), np.uint8)
        with self.assertRaises(FileNotFoundError):
            export_predictions(
                runtime,
                self.args,
                iter(
                    [{"sample_id": 0, "prediction": mask, "truth": mask, "image": mask}]
                ),
            )
        self.assertEqual(root_file.read_text(), '{"keep":"full"}')
        self.assertTrue((self.result / "runs/case/inference_time.json").is_file())

    def test_static_timing_sources_keep_native_function_bodies(self):
        import ast

        manifest = json.loads((OWNER / "sources/manifest.json").read_text())
        for relative, entry in manifest.items():
            if not relative.startswith("maintained_sources/timing_adapters/"):
                continue
            self.assertIn("upstream_source", entry)
            # Static timing adapters must keep the original forward method
            # bodies; only timing decorators and explicit lifecycle calls differ.
            old = ast.parse((OWNER / entry["upstream_source"]).read_text())
            new = ast.parse((OWNER / relative).read_text())

            def functions(tree):
                result = {}
                for n in ast.walk(tree):
                    if isinstance(n, ast.FunctionDef) and any(
                        isinstance(d, ast.Attribute)
                        and isinstance(d.value, ast.Name)
                        and d.value.id == "_ftn"
                        for d in n.decorator_list
                    ):
                        result[n.name] = n
                return result

            old_functions = {
                n.name: n for n in ast.walk(old) if isinstance(n, ast.FunctionDef)
            }
            for name, node in functions(new).items():
                before = old_functions[name]
                node.decorator_list = []
                before.decorator_list = []
                # Ignore docstring whitespace changed by formatting.
                for fn in (node, before):
                    for x in ast.walk(fn):
                        if isinstance(x, ast.Constant) and isinstance(x.value, str):
                            x.value = " ".join(x.value.split())
                self.assertEqual(ast.dump(node), ast.dump(before), (relative, name))

    def test_export_without_evaluator_and_legacy_with_missing_images(self):
        runtime = NS(context=self.context, timing_complete=False)
        mask = np.ones((4, 5), np.uint8)
        image = Image.new("RGB", (5, 4), "white")
        records = [
            {"sample_id": 0, "prediction": mask, "truth": mask, "image": image},
            {"sample_id": 1, "prediction": [mask], "truth": [mask], "image": image},
            {"sample_id": 2, "prediction": [], "truth": [], "image": image},
            {
                "sample_id": 3,
                "prediction": np.stack([mask]),
                "truth": np.stack([mask]),
                "volume_source": self.data / "missing.nii.gz",
            },
            {
                "sample_id": 4,
                "group": "video",
                "prediction": mask,
                "truth": mask,
                "image": image,
            },
            {
                "sample_id": 5,
                "group": "video",
                "prediction": np.zeros_like(mask),
                "truth": mask,
                "image": image,
            },
        ]
        output = export_predictions(runtime, self.args, iter(records))
        run = self.root / output["bundle"]
        self.assertFalse((run / "metrics.json").exists())
        self.assertFalse(self.context.paths.EVALUATOR.exists())
        evaluator_path = self.context.paths.EVALUATOR
        shutil.copyfile(OWNER.parent / "evaluate.py", evaluator_path)
        evaluator = load(evaluator_path)
        scored = evaluator.evaluate_coco(run)
        self.assertAlmostEqual(scored["miou"], 0.9)
        protocol = json.loads((run / "protocol.json").read_text())
        protocol["media_policy"] = "shared-relative-native-or-lossless-png"
        import hashlib

        for shard in protocol["shards"]:
            p = run / shard["annotations"]
            data = json.loads(p.read_text())
            for im in data["images"]:
                im["file_name"] = "dataset/_decoded_images/missing.png"
            p.write_text(json.dumps(data))
            shard["annotations_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        (run / "protocol.json").write_text(json.dumps(protocol))
        self.assertAlmostEqual(evaluator.evaluate_coco(run)["miou"], 0.9)
        self.assertFalse(list(self.root.rglob("*.png")))

    def test_falcon_does_not_score_or_export_png(self):
        mask = {"size": [4, 5], "counts": [0, 20]}
        # COCO RLE used by native Falcon is compressed.
        from pycocotools import mask as api

        mask = api.encode(np.asfortranarray(np.ones((4, 5), np.uint8)))
        samples = [
            {"image": Image.new("RGB", (5, 4)), "expression": "item", "masks": [mask]}
        ]

        class Sequence:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Engine:
            calls = 0

            def generate(self, sequences, **kwargs):
                self.calls += 1
                for seq in sequences:
                    seq.output_aux = NS(masks_rle=[mask])

        engine = Engine()
        timer = NS(
            watch_falcon=lambda e: None, begin=lambda: None, finish=lambda *a: None
        )
        out = self.root / "predictions.jsonl"
        profile = {
            "max_dimension": 1024,
            "min_dimension": 256,
            "max_new_tokens": 2048,
            "hr_upsample_ratio": 8,
            "shrink_image": True,
        }
        with patch.object(
            Image.Image, "save", side_effect=AssertionError("No PNG may be written")
        ):
            predict_samples(
                engine,
                NS(eos_token_id=1),
                samples,
                profile,
                out,
                sequence_type=Sequence,
                sampling_type=lambda **kw: kw,
                prompt_builder=lambda t, k: t,
                timer=timer,
            )
        row = json.loads(out.read_text())
        self.assertIn("image_size", row)
        self.assertNotIn("source_image", row)
        self.assertEqual(engine.calls, 1)
        self.assertFalse(any(k in row for k in ("f1", "miou", "score")))
        self.assertFalse(list(self.root.rglob("*.png")))

    def test_request_validation_does_not_need_gt(self):
        image = self.root / "input.jpg"
        Image.new("RGB", (4, 4)).save(image)
        self.assertEqual(
            validate_request(
                self.context,
                {"kind": "image-point", "image": str(image), "point": [1, 1]},
            ),
            "image-point",
        )
        self.assertNotIn(
            "annotations", {"kind": "image-point", "image": str(image), "point": [1, 1]}
        )
        for model in (OWNER / "models").iterdir():
            spec = json.loads((model / "inference/config.json").read_text())
            self.assertTrue(CAPABILITIES[spec["backend"]])


if __name__ == "__main__":
    unittest.main()
