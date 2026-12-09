"""Synchronized timing of inference batches."""
import json
import time

import torch


class ForwardTiming:
    def __init__(self, device):
        self.device = device
        self.seconds = []
        self.pending = False

    def start(self, module, inputs):
        if self.pending:
            torch.musa.synchronize(self.device)
            self.started = time.perf_counter()

    def stop(self, module, inputs, result):
        if self.pending:
            torch.musa.synchronize(self.device)
            self.seconds.append(time.perf_counter() - self.started)
            self.pending = False

    def save(self, path):
        data = {"device": str(self.device), "scope": "Synchronized YOLOv8s detector forward",
                "model_calls": len(self.seconds), "model_call_seconds": sum(self.seconds),
                "calls_seconds": self.seconds}
        path.write_text(json.dumps(data, indent=2) + "\n")
