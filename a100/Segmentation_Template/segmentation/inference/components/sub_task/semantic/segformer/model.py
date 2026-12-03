"""加载本地 SegFormer 权重，执行同步前向并解码 ADE20K 类别。"""

import time

import torch
from torch.nn.functional import interpolate

NUM_LABELS = 150


def load_model(weights, device, precision):
    """加载本地模型和图像处理器，校验 150 类配置并切换到指定设备和精度。"""
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(str(weights), local_files_only=True)
    model = AutoModelForSemanticSegmentation.from_pretrained(
        str(weights), local_files_only=True
    )
    if model.config.model_type != "segformer" or model.config.num_labels != NUM_LABELS:
        raise ValueError("Expected an ADE20K SegFormer checkpoint with 150 labels.")
    dtype = torch.float16 if precision == "fp16" else torch.float32
    return processor, model.to(device=device, dtype=dtype).eval()


def predict(processor, model, image, output_size, device, precision):
    """预处理图像并计时执行前向，再将输出缩放到目标尺寸并取逐像素类别。"""
    encoded = processor(images=image, return_tensors="pt")
    dtype = torch.float16 if precision == "fp16" else torch.float32
    inputs = {
        name: value.to(
            device=device, dtype=dtype if value.is_floating_point() else None
        )
        for name, value in encoded.items()
    }

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model(**inputs)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    # 先把各类别的 logits 插值到评测尺寸，再逐像素选择类别。
    logits = interpolate(
        output.logits.float(), size=output_size, mode="bilinear", align_corners=False
    )
    return logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy(), elapsed
