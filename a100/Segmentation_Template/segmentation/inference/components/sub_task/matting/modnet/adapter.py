"""封装 MODNet 的图像预处理、ONNX 推理和前景掩码生成。"""

import math

import numpy as np
from inference.forward_timing import ForwardMeter
from inference.prediction import binary_prediction
from PIL import Image


def preprocess_onnx(image, input_shape):
    """按 ONNX 输入形状缩放并归一化图像，输出连续的 NCHW 张量。"""
    height, width = input_shape[-2:]
    image_width, image_height = image.size
    short_edge = min(image_width, image_height)
    scaled_width = int(512 * image_width / short_edge)
    scaled_height = int(512 * image_height / short_edge)
    width = width if isinstance(width, int) else max(32, scaled_width // 32 * 32)
    height = height if isinstance(height, int) else max(32, scaled_height // 32 * 32)
    mean, std = ([0.5] * 3, [0.5] * 3)
    size = (width, height)
    x = np.asarray(image.resize(size, Image.Resampling.BILINEAR), np.float32) / 255
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def postprocess_onnx(output, original_size):
    """提取单通道前景预测，量化为 8 位图并缩放回原图尺寸。"""
    result = np.asarray(output).squeeze()
    if result.ndim != 2:
        raise ValueError(f"Expected one ONNX foreground plane, got {result.shape}")
    return np.asarray(
        Image.fromarray((np.clip(result, 0, 1) * 255).astype(np.uint8)).resize(
            original_size, Image.Resampling.BILINEAR
        )
    )


class OnnxAdapter:
    """管理 MODNet 的 ONNX 会话及目标设备。"""
    def __init__(self, config, weight, device):
        """创建 CPU 或 CUDA 会话，检查 CUDA 主执行提供程序并读取模型输入定义。"""
        import onnxruntime as ort

        self.config = config
        if not weight.is_file():
            raise FileNotFoundError(weight)
        providers = ["CPUExecutionProvider"]
        if str(device).startswith("cuda"):
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("ONNX CUDAExecutionProvider unavailable")
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": int(str(device).split(":")[-1])
                        if ":" in str(device)
                        else 0
                    },
                ),
                "CPUExecutionProvider",
            ]
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(config.get("cpu_threads", 4))
        if str(device).startswith("cuda"):
            import torch

            # 初始化 ONNX Runtime 会话前，先由 PyTorch 加载 CUDA 运行库。
            torch.cuda.init()
        self.session = ort.InferenceSession(
            str(weight), sess_options=options, providers=providers
        )
        if (
            str(device).startswith("cuda")
            and self.session.get_providers()[0] != "CUDAExecutionProvider"
        ):
            raise RuntimeError(
                "ONNX CUDA provider initialization failed; refusing silent CPU fallback"
            )
        self.input = self.session.get_inputs()[0]


def create_adapter(config, weight, device, precision):
    """校验 MODNet 和 FP32 配置，创建支持同步前向计时的适配器。"""
    if config.get("family") != "modnet" or precision != "fp32":
        raise ValueError("This ONNX adapter expects MODNet and fp32.")
    return _ForwardTimedAdapter(OnnxAdapter(config, weight, device), device)


class _ForwardTimedAdapter:
    """将逐样本前向耗时和执行信息附加到统一预测结构。"""

    def __init__(self, adapter, device):
        """初始化前向计时器、执行函数和逐样本统计记录。"""
        self.adapter = adapter
        self.meter = ForwardMeter(device)
        self.runner = _create_forward_runner(adapter, device, self.meter)
        self.rows = []

    def predict(self, sample):
        """前向预测一个样本，校验计时结果并记录本次后端调用。"""
        before_seconds, before_calls = self.meter.seconds, self.meter.calls
        prediction = self.runner(sample)
        seconds = self.meter.seconds - before_seconds
        calls = self.meter.calls - before_calls
        if calls < 1 or not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError(
                "Every source sample requires valid isolated forward timing"
            )
        prediction.forward_seconds = float(seconds)
        details = {
            "forward_calls": calls,
            "component_calls": dict(getattr(self.runner, "last_call_counts", {})),
            "window_count": int(getattr(self.runner, "last_window_count", 0)),
            "source_sample_unit": self.runner.sample_unit,
            "forward_scope": self.runner.timing_scope,
        }
        prediction.metadata["forward_scope"] = self.runner.timing_scope
        prediction.metadata["forward_timing"] = details
        self.rows.append({"forward_seconds": seconds, **details})
        return prediction

    def reset_forward_timing(self):
        """清除预热阶段的计时及样本记录。"""
        if hasattr(self.runner, "reset"):
            self.runner.reset()
        self.meter.reset()
        self.rows.clear()

    def forward_timing_metadata(self, expected_count):
        """核对计时样本数并返回前向总耗时、均值和后端调用统计。"""
        if not self.rows or len(self.rows) != expected_count:
            raise ValueError(
                "Forward timed source sample count does not match inference coverage"
            )
        total = sum(row["forward_seconds"] for row in self.rows)
        return {
            "total_forward_seconds": total,
            "mean_forward_ms": 1000 * total / len(self.rows),
            "sample_count": len(self.rows),
            "timed_source_samples": len(self.rows),
            "forward_timed_sample_count": len(self.rows),
            "forward_call_count": sum(row["forward_calls"] for row in self.rows),
            "source_sample_unit": self.runner.sample_unit,
            "forward_scope": self.runner.timing_scope,
            "boundaries": list(self.runner.boundary_names),
            "warmup_excluded": True,
            "backend_initialization_forwards_excluded": int(
                getattr(self.runner, "backend_initialization_forwards", 0)
            ),
            "forward_time_reason": None,
            "forward_timing_version": "inline-forward/v1",
            "timing_definition": "synchronized model forward sum / timed source samples; excludes external preprocessing, input upload/output download, postprocessing and export",
        }

    def forward_execution_metadata(self):
        """复制并返回执行提供程序、设备和输入输出绑定信息。"""
        return dict(getattr(self.runner, "execution_metadata", {}))

    def close(self):
        """调用执行函数提供的资源清理入口。"""
        if hasattr(self.runner, "close"):
            self.runner.close()


def _create_forward_runner(adapter, device, meter):
    """校验 ONNX 会话的设备及输入类型，创建使用设备端 I/O 绑定的推理函数。"""
    import numpy as onnx_np
    import onnxruntime as onnx_ort

    requested = str(device).lower()
    if requested == "cuda" or (
        requested.startswith("cuda:") and requested[5:].isdigit()
    ):
        backend_device = "cuda"
        device_id = int(requested[5:]) if ":" in requested else 0
        providers = adapter.session.get_providers()
        if not providers or providers[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                "ONNX CUDA timing requires CUDAExecutionProvider as the primary initialized provider; graph node placement is not verified"
            )
        adapter.session.disable_fallback()
    elif requested == "cpu":
        backend_device, device_id = "cpu", 0
    else:
        raise ValueError("Unsupported ONNX timing device: " + str(device))
    if len(adapter.session.get_inputs()) != 1:
        raise RuntimeError(
            "Native ONNX segmentation adapter must have exactly one input"
        )
    input_type = adapter.input.type
    if input_type not in {"tensor(float)", "tensor(float16)"}:
        raise RuntimeError("Unsupported native ONNX input precision: " + input_type)
    dtype = onnx_np.float16 if input_type == "tensor(float16)" else onnx_np.float32
    outputs = adapter.session.get_outputs()
    if not outputs:
        raise RuntimeError("ONNX model has no outputs")
    cached_shape, cached_outputs = None, None
    cuda_session_initialized = backend_device != "cuda"

    def run_sample(sample):
        """绑定输入和输出，计时执行一次前向，再将输出解码为二值预测。"""
        nonlocal cached_shape, cached_outputs, cuda_session_initialized
        run_sample.last_call_counts = {}
        image = sample.image.convert("RGB")
        tensor = onnx_np.ascontiguousarray(
            preprocess_onnx(image, adapter.input.shape), dtype=dtype
        )
        if not cuda_session_initialized:
            # 首次执行 I/O 绑定前先初始化 CUDA 会话。此次传输和前向在计时区间之外。
            adapter.session.run(None, {adapter.input.name: tensor})
            providers = adapter.session.get_providers()
            if not providers or providers[0] != "CUDAExecutionProvider":
                raise RuntimeError(
                    "ONNX CUDA provider was lost during session initialization; refusing to time a fallback session"
                )
            cuda_session_initialized = True
            run_sample.backend_initialization_forwards += 1
            run_sample.execution_metadata[
                "cuda_session_run_initialization_forwards"
            ] = 1
            run_sample.execution_metadata["output_download_performed"] = True
        # 将输入准备到目标设备并等待传输完成，然后开始计时。
        resident = onnx_ort.OrtValue.ortvalue_from_numpy(
            tensor, backend_device, device_id
        )
        if resident.device_name().lower() != backend_device:
            raise RuntimeError("ONNX input is not resident on the requested device")
        binding = adapter.session.io_binding()
        binding.bind_ortvalue_input(adapter.input.name, resident)
        binding.synchronize_inputs()
        shape = tuple(tensor.shape)
        if shape != cached_shape:
            # 输入形状改变时重新推断输出尺寸，并保留 OrtValue 以复用输出内存。
            cached_shape, cached_outputs = None, None
            for output in outputs:
                binding.bind_output(
                    output.name, device_type=backend_device, device_id=device_id
                )
            adapter.session.run_with_iobinding(binding)
            run_sample.backend_initialization_forwards += 1
            binding.synchronize_outputs()
            values = binding.get_outputs()
            if len(values) != len(outputs) or any(
                value.device_name().lower() != backend_device for value in values
            ):
                raise RuntimeError(
                    "ONNX output allocation is not resident on the requested device"
                )
            cached_shape, cached_outputs = shape, values
        for output, value in zip(outputs, cached_outputs):
            binding.bind_ortvalue_output(output.name, value)
        before = meter.seconds
        meter.measure(
            lambda: adapter.session.run_with_iobinding(binding),
            synchronize=binding.synchronize_outputs,
        )
        seconds = meter.seconds - before
        run_sample.last_call_counts = {"session.run_with_iobinding": 1}
        # 同步计时结束后，将首个输出读回主机并恢复为前景掩码。
        output = cached_outputs[0].numpy()
        run_sample.execution_metadata["output_download_performed"] = True
        mask = postprocess_onnx(output, image.size)
        return binary_prediction(
            mask.astype(onnx_np.float32) / 255,
            adapter.config.get("threshold", 0.5),
            seconds,
            native_family="modnet",
            providers=adapter.session.get_providers(),
            actual_precision=f"{input_type} input; FP32 checkpoint",
        )

    run_sample.timing_scope = "onnx_run_with_resident_device_io"
    run_sample.sample_unit = "image"
    run_sample.boundary_names = ["session.run_with_iobinding"]
    run_sample.last_call_counts = {}
    run_sample.backend_initialization_forwards = 0
    run_sample.execution_metadata = {
        "onnxruntime_version": getattr(onnx_ort, "__version__", "unknown"),
        "providers": list(adapter.session.get_providers()),
        "automatic_runtime_provider_fallback_disabled": backend_device == "cuda",
        "node_placement_verified": False,
        "internal_graph_routing": "not_verified; registered providers may execute different graph nodes",
        "input_output_device": backend_device,
        "device_id": device_id,
        "input_dtype": input_type,
        "synchronization": "IOBinding.synchronize_outputs",
        "external_input_upload_excluded": True,
        "output_download_performed": False,
        "timed_output_download_performed": False,
        "output_download_excluded": True,
        "cuda_session_run_initialization": "once_before_first_iobinding"
        if backend_device == "cuda"
        else "not_required",
        "cuda_session_run_initialization_forwards": 0,
        "initialization_host_io_excluded": True,
        "output_allocation_priming_excluded": True,
    }
    return run_sample
