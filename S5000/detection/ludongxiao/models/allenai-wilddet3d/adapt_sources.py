"""Port the project's WildDet3D inference snapshot from its single-device reference."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "native"
SOURCE = ROOT / "source/WildDet3D"


def replace(path, pairs):
    text = path.read_text()
    for current, updated in pairs:
        text = text.replace(current, updated)
    path.write_text(text)


def main():
    original = NATIVE / "m27_test_npu.py"
    target = NATIVE / "test_musa.py"
    target.write_text(original.read_text())
    replace(target, [
        ("single Ascend device", "single MUSA device"),
        ("import torch_npu  # Register the NPU device before constructing the model.", "import torch_musa"),
        ("AscendAccelerator", "MusaAccelerator"),
        ("torch.npu", "torch.musa"),
        ('"npu:0"', '"musa:0"'),
        ('name = "npu"', 'name = "musa"'),
        ("one NPU", "one MUSA device"),
        ('"npu:0 is unavailable"', '"musa:0 is unavailable"'),
        ("    torch.musa.set_compile_mode(jit_compile=False)", "    torch.set_float32_matmul_precision(\"highest\")\n    torch.backends.musa.matmul.allow_tf32 = False\n    torch.backends.mudnn.allow_tf32 = False"),
    ])
    replace(NATIVE / "m27_native_config.py", [
        ("HERE.parents[1] / 'weights/allenai/WildDet3D/", "HERE.parent / 'weights/"),
    ])
    replace(NATIVE / "m27_iou.py", [
        ('HERE.parents[1]\n    / "resources/runtime/assets/workspace/official_sources/object_detection"', 'HERE.parent / "source"'),
    ])
    for name in (
        "wilddet3d/depth/lingbot_backend.py",
        "wilddet3d/optimize.py",
        "wilddet3d/ops/nystrom.py",
        "wilddet3d/ops/profiler.py",
        "wilddet3d/inference.py",
        "third_party/sam3/sam3/model_builder.py",
    ):
        replace(SOURCE / name, [('torch.npu', 'torch.musa'), ('"npu"', '"musa"'), ('npu:0', 'musa:0')])
    # The shared torchvision build provides ROIAlign on CPU.
    replace(SOURCE / "third_party/sam3/sam3/model/geometry_encoders.py", [
        (
            "                img_feats, boxes_xyxy.float().transpose(0, 1).unbind(0), self.roi_size\n            )",
            "                img_feats.cpu(), boxes_xyxy.float().cpu().transpose(0, 1).unbind(0), self.roi_size\n            ).to(img_feats.device)",
        ),
    ])


if __name__ == "__main__":
    main()
