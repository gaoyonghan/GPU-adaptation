"""通过模型配置中的 adapter 字段按需加载对应的适配器模块。"""

from importlib import import_module

ADAPTERS = {
    "segformer_ade20k": ".sub_task.semantic.segformer.adapter",
    "modnet_onnx": ".sub_task.matting.modnet.adapter",
}


def create_adapter(config, weights, device, precision):
    """查找适配器入口并用指定配置、权重、设备和精度创建实例。"""
    adapter = config["adapter"]
    if adapter not in ADAPTERS:
        raise ValueError(f"Unsupported model adapter: {adapter!r}")
    module = import_module(ADAPTERS[adapter], __package__)
    return module.create_adapter(config, weights, device, precision)
