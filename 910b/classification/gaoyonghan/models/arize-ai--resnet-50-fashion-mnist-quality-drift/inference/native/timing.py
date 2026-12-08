"""Observe the published forward call without replacing its implementation."""
import time


class ForwardTimer:
    def __init__(self, model, device):
        import torch
        import torch_npu
        self.torch = torch
        self.device = torch.device(device)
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
        self.torch.npu.synchronize(self.device)
        self.pending = (time.perf_counter(), count)

    def after(self, model, args, kwargs, output):
        if not self.active:
            return
        start, count = self.pending
        self.torch.npu.synchronize(self.device)
        self.records.append((time.perf_counter() - start, count))
        self.pending = None

    def summary(self, skip=0):
        records = self.records[skip:]
        seconds = [elapsed for elapsed, count in records]
        count = sum(count for elapsed, count in records)
        total = sum(seconds)
        return {'forward_seconds':total,'timed_images':count,'timed_batches':len(records),
                'actual_batch_sizes':[n for elapsed,n in records],
                'forward_amortized_ms_per_image':1000*total/count if count else None,
                'forward_images_per_second':count/total if total else None,
                'forward_method':'synchronized NPU perf_counter',
                'batch_forward_seconds':seconds}

    def close(self):
        for handle in self.handles:
            handle.remove()


def synchronize(device):
    import torch
    import torch_npu
    torch.npu.synchronize(device)
