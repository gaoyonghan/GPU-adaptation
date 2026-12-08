"""Observe the published forward call without replacing its implementation."""
import time


class ForwardTimer:
    def __init__(self, model, device):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != 'npu' or self.device.index is None:
            raise ValueError('NPU-only execution requires npu:x')
        self.active = False
        self.records = []
        self.pending = None
        self.handles = [model.register_forward_pre_hook(self.before, with_kwargs=True),
                        model.register_forward_hook(self.after, with_kwargs=True)]

    def before(self, model, args, kwargs):
        if not self.active:
            return
        tensor = next((v for v in list(args)+list(kwargs.values()) if self.torch.is_tensor(v) and v.ndim), None)
        count = int(tensor.shape[0]) if tensor is not None else None
        if count is None:
            raise ValueError('Cannot establish timed forward batch size')
        synchronize(self.device)
        self.pending = (time.perf_counter(), count)

    def after(self, model, args, kwargs, output):
        if not self.active:
            return
        start, count = self.pending
        synchronize(self.device)
        self.records.append((time.perf_counter() - start, count))
        self.pending = None

    def summary(self, skip=0):
        records = self.records[skip:]
        seconds = [elapsed for elapsed, _ in records]
        count = sum(size for _, size in records)
        total = sum(seconds)
        return {'forward_seconds': total, 'timed_images': count, 'timed_batches': len(records),
                'actual_batch_sizes': [size for _, size in records],
                'forward_amortized_ms_per_image': 1000 * total / count if count else None,
                'forward_images_per_second': count / total if total else None,
                'forward_method': 'NPU synchronize plus perf_counter',
                'batch_forward_seconds': seconds}

    def close(self):
        for handle in self.handles:
            handle.remove()


def synchronize(device):
    import torch
    torch.npu.synchronize(device)
