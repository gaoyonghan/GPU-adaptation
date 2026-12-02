"""A resident Transformers.js model with a JSON-lines control channel."""

import json
import os
import shutil
import subprocess
import sys
import threading


class NodePredictor:
    def __init__(self, runtime):
        self.runtime = runtime
        node = os.environ.get("MASK_NODE_BINARY") or shutil.which("node")
        if not node:
            raise RuntimeError("Node.js 20+ is required")
        major = int(
            subprocess.check_output(
                [node, "-p", 'process.versions.node.split(".")[0]'], text=True
            )
        )
        if major < 20:
            raise RuntimeError("Node.js 20+ is required")
        script = runtime.model / "test_code/inference.mjs"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(runtime.context.node_source)
        self.child = subprocess.Popen(
            [
                node,
                str(script),
                "--worker",
                str(runtime.model),
                runtime.context.spec["backend"],
                runtime.args.device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.sequence = 0
        self.log = threading.Thread(target=self._logs, args=(sys.stderr,), daemon=True)
        self.log.start()

    def _logs(self, destination):
        for line in self.child.stderr:
            print(line, end="", file=destination, flush=True)

    def infer(self, dataset, manifest, output, batch_size):
        self.sequence += 1
        command = {
            "id": self.sequence,
            "dataset_root": str(dataset),
            "manifest": str(manifest),
            "output": str(output),
            "batch_size": batch_size,
        }
        self.child.stdin.write(json.dumps(command) + "\n")
        self.child.stdin.flush()
        response = self.child.stdout.readline()
        if not response:
            raise RuntimeError(f"Node worker exited with {self.child.wait()}")
        value = json.loads(response)
        if value["id"] != self.sequence:
            raise RuntimeError("Unexpected Node response id")
        if not value["ok"]:
            raise RuntimeError(value["error"])

    def image(self, image, request):
        path = self.runtime.context.paths.project_path(request["image"])
        manifest = self.runtime.work / "request.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "sample_id": "0",
                    "image": path.name,
                    "point": request["point"],
                    "original": {},
                }
            )
            + "\n"
        )
        output = self.runtime.result / f"request_{self.sequence + 1}.jsonl"
        try:
            self.infer(path.parent, manifest, output, 1)
            record = json.loads(output.read_text())
            self.runtime.forward_timing.seconds = record["forward_latency_s"]
            return [record["prediction"]]
        finally:
            output.unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)

    def close(self):
        try:
            self.child.stdin.close()
        except BrokenPipeError:
            pass  # The exited worker no longer has a stdin reader.
        try:
            self.child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.child.terminate()
            self.child.wait()
        self.log.join()
        self.child.stdout.close()
        self.child.stderr.close()
