"""Framework-specific model construction; preprocessing settings are unchanged."""

import json

from .model_output import labels as _labels


def build_tensorflow(self):
    directory = self.model_dir
    if self.device.type == "musa":
        raise RuntimeError("Original TensorFlow model has no verified MUSA route")
    import tensorflow as tf
    from transformers import AutoImageProcessor, TFAutoModelForImageClassification

    self.tf = tf
    self.tf_device = "/CPU:0"
    if self.device.type == "cuda":
        devices = tf.config.list_logical_devices("GPU")
        index = self.device.index or 0
        if index >= len(devices):
            raise RuntimeError("TensorFlow cannot use the requested CUDA device")
        self.tf_device = f"/GPU:{index}"
    self.processor = AutoImageProcessor.from_pretrained(
        directory, local_files_only=True
    )
    with tf.device(self.tf_device):
        self.tf_model = TFAutoModelForImageClassification.from_pretrained(
            directory, local_files_only=True
        )
    self.labels = _labels(self.tf_model)
    return


def build_yolo(self):
    directory = self.model_dir
    from ultralytics import YOLO

    if self.device.type == "musa":
        from torchvision import ops

        original_nms = ops.nms

        def nms(boxes, scores, threshold):
            if boxes.device.type != "musa":
                return original_nms(boxes, scores, threshold)
            return original_nms(boxes.cpu(), scores.cpu(), threshold).to(boxes.device)

        ops.nms = nms

    weights = sorted(directory.glob("*.pt"))
    if len(weights) != 1:
        raise ValueError(f"Expected exactly one YOLO checkpoint, got {len(weights)}")
    self.model = YOLO(str(weights[0]))
    self.labels = {int(k): str(v) for (k, v) in self.model.names.items()}
    return


def build_onnx_age_gender(self):
    directory = self.model_dir
    if self.device.type == "musa":
        raise RuntimeError("Original ONNX model requires a verified MUSA Execution Provider")
    import onnxruntime as ort
    from transformers import AutoImageProcessor

    providers = ["CPUExecutionProvider"]
    if self.device.type == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDA requested, but ONNX Runtime has no CUDA provider")
        providers.insert(
            0, ("CUDAExecutionProvider", {"device_id": self.device.index or 0})
        )
    self.session = ort.InferenceSession(
        str(directory / "onnx" / "model.onnx"), providers=providers
    )
    if (
        self.device.type == "cuda"
        and self.session.get_providers()[0] != "CUDAExecutionProvider"
    ):
        raise RuntimeError(
            "ONNX Runtime failed to activate the requested CUDA provider"
        )
    self.processor = AutoImageProcessor.from_pretrained(
        directory, local_files_only=True
    )
    self.labels = {0: "male", 1: "female"}
    return


def build_infobay(self):
    torch = self.torch
    directory = self.model_dir
    from torchvision.models import resnet18
    from torchvision.transforms import Compose, Grayscale, Normalize, Resize, ToTensor

    self.model = resnet18(weights=None)
    self.model.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    self.model.fc = torch.nn.Linear(512, 5)
    self.model.load_state_dict(
        torch.load(
            directory / "pytorch_model.bin", map_location="cpu", weights_only=True
        )
    )
    self.labels = dict(enumerate(json.loads((directory / "classes.json").read_text())))
    self.transform = Compose(
        [Grayscale(1), Resize((224, 224)), ToTensor(), Normalize([0.5], [0.5])]
    )
    return


def build_dima(self):
    directory = self.model_dir
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    from transformers import ViTForImageClassification, ViTImageProcessor

    processor = ViTImageProcessor.from_pretrained(directory, local_files_only=True)
    self.model = ViTForImageClassification.from_pretrained(
        directory, local_files_only=True
    )
    size = processor.size["height"]
    self.transform = Compose(
        [
            Resize((size, size)),
            ToTensor(),
            Normalize(processor.image_mean, processor.image_std),
        ]
    )
    self.labels = _labels(self.model)
    return


def build_sumsub(self):
    torch = self.torch
    directory = self.model_dir
    module = self.runtime.import_source(self.runtime.model_key + "/diffusions5M.py")
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    self.model = module.Model5M()
    self.model.load_state_dict(
        torch.load(directory / "diffusions5M.pt", map_location="cpu", weights_only=True)
    )
    self.transform = Compose(
        [
            Resize((224, 224)),
            ToTensor(),
            Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    self.labels = {0: "human", 1: "AI"}
    return


def build_aim(self):
    torch = self.torch
    directory = self.model_dir
    self.runtime.add_import_path("_shared_test_resources/code/ml-aim/aim-v1")
    from aim.v1.torch.data import val_transforms
    from aim.v1.torch.models import AIMForImageClassification

    if (directory / "model.safetensors").is_file():
        self.model = AIMForImageClassification.from_pretrained(
            str(directory), local_files_only=True
        )
    else:
        config = json.loads((directory / "config.json").read_text())
        with torch.device("meta"):
            self.model = AIMForImageClassification(config=config)
        state = torch.load(
            directory / "pytorch_model.bin",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        mismatch = self.model.load_state_dict(state, strict=False, assign=True)
        if mismatch.missing_keys:
            raise RuntimeError(f"Missing AIM parameters: {mismatch.missing_keys}")
    self.transform = val_transforms(224)
    self.labels = {i: str(i) for i in range(1000)}
    return


def build_lsnet(self):
    torch = self.torch
    directory = self.model_dir
    source_dir = self._option(
        "source_dir", "_shared_test_resources/official_sources/lsnet"
    )
    self.runtime.add_import_path(source_dir)
    self.runtime.add_import_path(source_dir + "/detection")
    from timm.models import create_model
    from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

    # Import the bundled official model module first; its decorator registers
    # lsnet_b with timm. Importing the repository directory alone does not.
    import model.lsnet  # noqa: F401

    if self.device.type == "musa":
        from model.ska import SKA
        from .musa_ops import ska_forward

        SKA.forward = ska_forward

    self.model = create_model("lsnet_b", num_classes=1000, distillation=False)
    state = torch.load(
        directory / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    state = state.get("model", state.get("state_dict", state))
    mismatch = self.model.load_state_dict(state, strict=False)
    if mismatch.missing_keys:
        raise RuntimeError(f"Missing LSNet parameters: {mismatch.missing_keys}")
    self.transform = Compose(
        [
            Resize(256, interpolation=3),
            CenterCrop(224),
            ToTensor(),
            Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    self.labels = {i: str(i) for i in range(1000)}
    return


def build_timm(self):
    directory = self.model_dir
    source = "_shared_test_resources/official_sources/timm"
    if (self.runtime.root / source / "timm" / "__init__.py").is_file():
        self.runtime.add_import_path(source)
    from timm.data import create_transform, resolve_data_config
    from timm.models import create_model, load_checkpoint

    name = self._option("model_name", self.runtime.model_key.split("__", 1)[1])
    self.model = create_model(name, pretrained=False)
    load_checkpoint(self.model, str(directory / "model.safetensors"))
    self.data_config = resolve_data_config({}, model=self.model, use_test_size=True)
    self.naflex = "naflex" in name.lower()
    if not self.naflex:
        self.transform = create_transform(**self.data_config, is_training=False)
    self.labels = _labels(self.model)
    return


def build_nepa(self):
    directory = self.model_dir
    self.runtime.add_import_path(
        self._option(
            "official_source_dir", "_shared_test_resources/official_sources/nepa"
        )
    )
    from models.vit_nepa import ViTNepaConfig, ViTNepaForImageClassification
    from torchvision.transforms import (
        CenterCrop,
        Compose,
        InterpolationMode,
        Normalize,
        Resize,
        ToTensor,
    )

    config = ViTNepaConfig.from_pretrained(directory, local_files_only=True)
    self.model = ViTNepaForImageClassification.from_pretrained(
        directory, config=config, local_files_only=True
    )
    self.transform = Compose(
        [
            Resize(256, interpolation=InterpolationMode.BICUBIC),
            CenterCrop((224, 224)),
            ToTensor(),
            Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    self.labels = _labels(self.model)
    return


def build_mammoscreen(self):
    directory = self.model_dir
    from transformers import AutoModel

    self.model = AutoModel.from_pretrained(
        directory, local_files_only=True, trust_remote_code=True
    )
    self.crop_model = (
        AutoModel.from_pretrained(
            directory / "test_code/upstream/mammo-crop",
            local_files_only=True,
            trust_remote_code=True,
        )
        .to(self.device)
        .eval()
    )
    self.labels = {0: "no cancer", 1: "cancer"}
    return


def build_ahcd(self):
    from torchvision.transforms import Compose, Grayscale, Normalize, Resize, ToTensor

    self.transform = Compose(
        [Grayscale(1), Resize((32, 32)), ToTensor(), Normalize([0.5], [0.5])]
    )
    return


def build_mambavision(self):
    from timm.data.transforms_factory import create_transform

    self.transform = create_transform(
        input_size=(3, 512, 512),
        is_training=False,
        mean=self.model.config.mean,
        std=self.model.config.std,
        crop_mode=self.model.config.crop_mode,
        crop_pct=self.model.config.crop_pct,
    )
    return


def build_converted_vit(self):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    checkpoint = self.runtime.paths.MODEL_DIR / "weights/s5000_vit"
    parity = json.loads((checkpoint / "conversion.json").read_text())
    if parity["source_hashes"] != self.runtime.sha256:
        raise ValueError("Converted ViT does not match the original checkpoint hashes")
    self.model = AutoModelForImageClassification.from_pretrained(checkpoint, local_files_only=True)
    self.processor = AutoImageProcessor.from_pretrained(self.model_dir, local_files_only=True)
    self.labels = _labels(self.model)


def build_converted_age_gender(self):
    from transformers import AutoImageProcessor
    from .onnx_torch import convert_age_gender

    parity = json.loads((self.runtime.paths.MODEL_DIR / "inference/onnx_musa_parity.json").read_text())
    relative = f"{self.runtime.model_key}/onnx/model.onnx"
    if parity["onnx_sha256"] != self.runtime.sha256[relative]:
        raise ValueError("ONNX graph does not match the verified conversion")
    self.model = convert_age_gender(self.model_dir / "onnx/model.onnx")
    self.processor = AutoImageProcessor.from_pretrained(self.model_dir, local_files_only=True)
    self.labels = {0: "male", 1: "female"}
