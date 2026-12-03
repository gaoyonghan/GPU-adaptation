"""将 SegFormer 的类别掩码和前向耗时转换为统一的预测结构。"""

from pathlib import Path

from inference.dataset import Prediction
from PIL import ImageOps

from . import model


class SemanticAdapter:
    """适配采用 ADE20K 协议的 SegFormer 权重并提供逐样本推理。"""

    def __init__(self, config, weights, device, precision):
        """保存设备、精度和适配器协议，并从本地加载处理器及模型。"""
        self.device = device
        self.precision = precision
        self.protocol = config["adapter_group"]
        self.processor, self.model = model.load_model(weights, device, precision)

    def predict(self, sample):
        """校正图像方向，按标注尺寸预测类别掩码并封装结果。"""
        image = ImageOps.exif_transpose(sample.image.convert("RGB"))
        output_size = (
            sample.target.shape
            if sample.target is not None
            else (image.height, image.width)
        )
        mask, forward_seconds = model.predict(
            self.processor, self.model, image, output_size, self.device, self.precision
        )
        return Prediction(
            semantic=mask,
            forward_seconds=forward_seconds,
            metadata={
                "source_file": str(Path(model.__file__).resolve()),
                "native_protocol": self.protocol,
                "ap_supported": False,
                "timing_scope": "model_forward",
                "precision": self.precision,
            },
        )


def create_adapter(config, weights, device, precision):
    """检查模型是否使用支持的 ADE20K 协议后创建适配器。"""
    if config.get("adapter_group") != "ade20k_shared":
        raise ValueError(
            f"Unsupported semantic adapter group: {config.get('adapter_group')!r}"
        )
    return SemanticAdapter(config, weights, device, precision)
