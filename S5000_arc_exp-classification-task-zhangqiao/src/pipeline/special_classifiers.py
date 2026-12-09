"""Local architectures and dataset readers for specialized classifier checkpoints."""
import hashlib
import io
import json
import sys
from importlib import import_module
from itertools import islice
from types import SimpleNamespace


def load_fastvit(model_root):
    import torch
    from timm.data import create_transform, resolve_data_config

    sys.path.insert(0, str(model_root / "inference/ml-fastvit-main"))
    model = import_module("models.fastvit").fastvit_ma36(inference_mode=True)
    checkpoint = torch.load(model_root / "weights/fastvit_ma36_reparam.pth.tar",
                            map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.pretrained_cfg = model.default_cfg
    processor = create_transform(**resolve_data_config({}, model=model, use_test_size=True), is_training=False)
    return model, processor


def load_cifar100(model_root):
    import timm
    import torch
    from torch import nn

    model = timm.create_model("resnet18", pretrained=False, num_classes=100)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    checkpoint = model_root / "weights/pytorch_model.bin"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.config = SimpleNamespace(id2label={i: str(i) for i in range(100)})
    processor = import_module("inference.adapter").CifarProcessor().transform
    return model, processor


def load_nvidia(model_root, mamba):
    from timm.data import create_transform

    if mamba:
        sys.path.insert(0, str(model_root / "inference/s5000"))
        sys.meta_path.insert(0, import_module("musa_inference").NativeRunner(model_root))
    model, processor = import_module("inference.model").load_model(model_root / "weights")
    if processor is not None:
        raise ValueError("Expected the native timm preprocessing configuration")
    cfg = model.config
    transform = create_transform(
        input_size=(3, 224, 224), is_training=False,
        mean=getattr(cfg, "mean", (0.485, 0.456, 0.406)),
        std=getattr(cfg, "std", (0.229, 0.224, 0.225)),
        crop_mode=getattr(cfg, "crop_mode", "center"),
        crop_pct=getattr(cfg, "crop_pct", 0.875),
        interpolation=getattr(cfg, "interpolation", "bilinear"),
    )
    return model, transform


def watermark_samples(model_root, dataset_root, limit):
    from PIL import Image
    from pyarrow.parquet import ParquetFile

    assets = model_root / "inference"
    binding = json.loads((assets / "dataset_binding.json").read_text(encoding="utf-8"))
    frozen = json.loads((assets / "dataset_manifest.json").read_text(encoding="utf-8"))
    if binding != frozen["binding"]:
        raise ValueError("Frozen watermark dataset binding differs")
    target = min(limit, binding["expected_images"]) if limit else binding["expected_images"]

    def rows():
        index = 0
        for shard, item in enumerate(binding["files"]):
            source = dataset_root / item["file"]
            with source.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Watermark dataset shard differs: {source}")
            parquet = ParquetFile(source)
            if parquet.metadata.num_rows != item["rows"]:
                raise ValueError(f"Watermark dataset row count differs: {source}")
            records = (row for batch in parquet.iter_batches(columns=["image", "label"], batch_size=32)
                       for row in batch.to_pylist())
            for local, row in enumerate(islice(records, target - index)):
                raw = row["image"]["bytes"]
                sample = {
                    "sample_id": f"train/shard_{shard:05d}/{local:06d}", "label": int(row["label"]),
                    "source_file": item["file"], "row_index": local, "global_index": index,
                    "image_sha256": hashlib.sha256(raw).hexdigest(),
                    "source_image_path": row["image"].get("path"),
                }
                if sample != frozen["samples"][index]:
                    raise ValueError(f"Watermark image or label differs at index {index}")
                index += 1
                with Image.open(io.BytesIO(raw)) as image:
                    yield sample["sample_id"], image.convert("RGB"), sample["label"]
            if index == target:
                return
    return rows(), target


def load_mobileclip(model_root, assets, device):
    import timm
    import torch
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Resize, ToTensor

    sys.path[:0] = [str(model_root / "inference/vendor"), str(model_root / "inference/ml-mobileclip")]
    from mobileclip.modules.common.mobileone import reparameterize_model
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES

    def sha(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    weights = model_root / "weights"
    provenance = json.loads((assets / "text_classifier_provenance.json").read_text(encoding="utf-8"))
    path = assets / "imagenet_text_classifier.pt"
    if (sha(weights / "mobileclip_s0.pt") != provenance["text_checkpoint_sha256"]
            or sha(path) != provenance["classifier_sha256"]):
        raise ValueError("MobileCLIP text checkpoint and pinned text classifier do not match")
    bank = torch.load(path, map_location="cpu", weights_only=True)
    features = bank["text_features"]
    if (bank["class_names"] != list(IMAGENET_CLASSNAMES) or bank["temperature"] != 100.0
            or features.shape != (1000, 512) or not features.isfinite().all().item()):
        raise ValueError("Invalid MobileCLIP ImageNet text classifier")
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    model = timm.create_model(
        config["architecture"], pretrained=False, num_classes=512,
        pretrained_cfg_overlay=config["pretrained_cfg"],
    )
    model.load_state_dict(torch.load(weights / "pytorch_model.bin", map_location="cpu", weights_only=True),
                          strict=True)
    model = reparameterize_model(model.eval())
    processor = Compose([Resize(256, interpolation=InterpolationMode.BILINEAR), CenterCrop(256), ToTensor()])
    return model, processor, features.T.contiguous().to(device)


def load_21k_base(model_root):
    import timm
    from safetensors.torch import load_file
    from timm.data import create_transform, resolve_model_data_config

    weights = model_root / "weights"
    config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    model = timm.create_model(
        config["architecture"], pretrained=False, num_classes=21843,
        global_pool=config["global_pool"], pretrained_cfg_overlay=config["pretrained_cfg"],
    )
    model.load_state_dict(load_file(str(weights / "model.safetensors")), strict=True)
    return model, create_transform(**resolve_model_data_config(model), is_training=False)
