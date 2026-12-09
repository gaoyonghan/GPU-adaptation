"""Run the original Vis4D test module and callbacks on a single MUSA device."""

import json
from importlib.machinery import ModuleSpec
import os
from pathlib import Path
import sys
import time
from types import ModuleType

import torch
import torch_musa
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.strategies import SingleDeviceStrategy
import vis4d
from vis4d.config import instantiate_classes
from vis4d.engine.callbacks import VisualizerCallback
from vis4d.engine.data_module import DataModule
from vis4d.engine.training_module import TrainingModule

from m27_iou import load_cpu_iou
from m27_native_config import get_config

DEVICE = torch.device("musa:0")


class MusaAccelerator(Accelerator):
    name = "musa"

    def setup_device(self, device):
        torch.musa.set_device(device)

    def get_device_stats(self, device):
        return torch.musa.memory_stats(device)

    def teardown(self):
        pass

    @staticmethod
    def parse_devices(devices):
        if devices != 1:
            raise ValueError("WildDet3D requires one MUSA device")
        return devices

    @staticmethod
    def get_parallel_devices(devices):
        return [DEVICE]

    @staticmethod
    def auto_device_count():
        return 1

    @staticmethod
    def is_available():
        return torch.musa.is_available()


class ModelTiming(Callback):
    def on_test_start(self, trainer, pl_module):
        self.seconds = []
        self.pre = pl_module.model.register_forward_pre_hook(self.start)
        self.post = pl_module.model.register_forward_hook(self.stop)

    def start(self, model, args):
        torch.musa.synchronize(DEVICE)
        self.started = time.perf_counter()

    def stop(self, model, args, output):
        torch.musa.synchronize(DEVICE)
        self.seconds.append(time.perf_counter() - self.started)

    def on_test_end(self, trainer, pl_module):
        self.pre.remove()
        self.post.remove()
        path = Path(os.environ["M27_RUN_DIR"]) / "timing.json"
        path.write_text(json.dumps({
            "device": str(DEVICE),
            "scope": "Synchronized model forward, including model postprocessing",
            "model_call_seconds": sum(self.seconds),
            "model_calls": len(self.seconds),
            "calls_seconds": self.seconds,
        }, indent=2) + "\n")


def main():
    if not torch.musa.is_available():
        raise RuntimeError("musa:0 is unavailable")
    torch.musa.set_device(DEVICE)
    torch.set_float32_matmul_precision("highest")
    torch.backends.musa.matmul.allow_tf32 = False
    torch.backends.mudnn.allow_tf32 = False
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(Path(sys.prefix) / "share/torch_extensions"))
    os.environ.setdefault("MAX_JOBS", "1")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    load_cpu_iou()

    # Import the stock Vis4D base helpers without registering unrelated models.
    zoo_name = "vis4d.zoo"
    zoo = ModuleType(zoo_name)
    zoo.__path__ = [str(Path(vis4d.__file__).parent / "zoo")]
    zoo.__spec__ = ModuleSpec(zoo_name, loader=None, is_package=True)
    sys.modules[zoo_name] = zoo
    vis4d.zoo = zoo
    config = get_config()
    callbacks = [
        callback for item in config.callbacks
        if not isinstance(callback := instantiate_classes(item), VisualizerCallback)
    ]
    callbacks.append(ModelTiming())
    trainer = Trainer(
        accelerator=MusaAccelerator(),
        strategy=SingleDeviceStrategy(device=DEVICE),
        devices=1,
        default_root_dir=config.output_dir,
        precision="32-true",
        limit_test_batches=config.pl_trainer.get("limit_test_batches", 1.0),
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=False,
    )
    module = TrainingModule(
        config.model, config.optimizers, None, None,
        instantiate_classes(config.test_data_connector),
        {**config.pl_trainer.to_dict(), **config.params.to_dict()},
        config.seed, None, config.compute_flops, config.check_unused_parameters,
    )
    trainer.test(module, datamodule=DataModule(config.data), verbose=False)


if __name__ == "__main__":
    main()
