"""为推理后端提供同步前向计时。"""

import math
import time


class ForwardMeter:
    """累计已同步的前向耗时，并避免嵌套计时重复计入。"""

    def __init__(self, device, sync=None):
        """记录运行设备与可选同步函数，并初始化统计计数。"""
        self.device = device
        self.sync = sync
        self.seconds = 0.0
        self.calls = 0
        self.depth = 0

    def synchronize(self):
        """调用后端同步函数，或等待目标 CUDA 设备完成当前任务。"""
        if self.sync is not None:
            self.sync()
        elif str(self.device).startswith("cuda"):
            import torch

            torch.cuda.synchronize(self.device)

    def record(self, seconds):
        """校验并累加一次前向耗时，更新调用次数。"""
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Forward duration must be finite and positive")
        self.seconds += float(seconds)
        self.calls += 1

    def measure(self, function, synchronize=None):
        """在同步边界之间测量一次调用，返回函数原有的输出。"""
        if self.depth:
            return function()
        sync = synchronize or self.synchronize
        sync()
        self.depth += 1
        try:
            begin = time.perf_counter()
            output = function()
            sync()
            seconds = time.perf_counter() - begin
        finally:
            self.depth -= 1
        self.record(seconds)
        return output

    def reset(self):
        """确认当前没有计时任务，再清空耗时与调用数。"""
        if self.depth:
            raise RuntimeError("Cannot reset an active timer")
        self.seconds, self.calls = 0.0, 0
