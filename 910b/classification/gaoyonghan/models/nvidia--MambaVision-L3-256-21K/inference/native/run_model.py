import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import os as _portable_os
from common import configure_native, select_torch_device as _select_torch_device
if __name__ == "__main__":
    _runtime_options = configure_native()
from common import PROJECT_ROOT as _PACKAGE_ROOT, WEIGHTS_ROOT as _WEIGHTS_ROOT, DATASET_ROOT as _DATASET_ROOT, OUTPUT_ROOT as _OUTPUT_ROOT
from timing import warmup_steps as _warmup_steps


# 原脚本直接保存逐样本结果，不新增推理入口或模型前向。
if __name__ == "__main__":
    import sys as _records_sys
    from pathlib import Path as _RecordsPath
    _records_sys.path.insert(0, str(_RecordsPath(__file__).resolve().parents[0]))
    from common import start as _start_records
    _test_record = _start_records(147, __file__, globals())

import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification


# ===== 1. 模型、数据集和评测参数 =====
MODEL_ID = "nvidia/MambaVision-L3-256-21K"
PROJECT_ROOT = _PACKAGE_ROOT
MODEL_DIR = _WEIGHTS_ROOT
BACKEND = "mambavision"
DATASET_DIR = _DATASET_ROOT/'ImageNet-1K'
VAL_DIR = DATASET_DIR / "val"
VAL_LABELS_PATH = DATASET_DIR / "LOC_val_solution.csv"
SYNSET_MAPPING_PATH = DATASET_DIR / "LOC_synset_mapping.txt"
RESULTS_PATH = _OUTPUT_ROOT/_portable_os.environ.get('MODEL_PHASE','full')/'m147/metrics.json'
if __name__ == "__main__":
    RESULTS_PATH = _test_record.output / "metrics.json"

BATCH_SIZE = int(_portable_os.environ.get('MODEL_BATCH_SIZE',64))
NUM_WORKERS = int(_portable_os.environ.get('MODEL_NUM_WORKERS',8))
WARMUP_STEPS = _warmup_steps(10)


class ImageNetValidationDataset(Dataset):
    def __init__(self, transform):
        with SYNSET_MAPPING_PATH.open(encoding="utf-8") as file:
            synsets = [line.split(maxsplit=1)[0] for line in file if line.strip()]
        synset_to_index = {synset: index for index, synset in enumerate(synsets)}

        with VAL_LABELS_PATH.open(newline="", encoding="utf-8") as file:
            rows = csv.DictReader(file)
            labels_by_image_id = {
                row["ImageId"]: synset_to_index[row["PredictionString"].split()[0]]
                for row in rows
            }

        self.image_paths = sorted(VAL_DIR.glob("*.JPEG"))
        self.labels = [labels_by_image_id[path.stem] for path in self.image_paths]
        max_images = int(_portable_os.environ.get("MAX_SAMPLES", "0"))
        if max_images:
            self.image_paths = self.image_paths[:max_images]
            self.labels = self.labels[:max_images]
        self.transform = transform

        if len(synsets) != 1000:
            raise ValueError(f"ImageNet-1K 映射应包含 1000 类，实际为 {len(synsets)} 类")
        expected_images = min(max_images, 50000) if max_images else 50000
        if len(self.image_paths) != expected_images:
            raise ValueError(
                f"ImageNet-1K val 应包含 {expected_images} 张图片，实际为 {len(self.image_paths)} 张"
            )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        with Image.open(self.image_paths[index]) as image:
            pixel_values = self.transform(image.convert("RGB"))
        return pixel_values, self.labels[index]


def find_weight_file():
    for filename in ("model.safetensors", "pytorch_model.bin"):
        path = MODEL_DIR / filename
        if path.is_file():
            return path
    raise FileNotFoundError(f"未找到模型权重文件: {MODEL_DIR}")


def load_model_and_transform():


    try:
        from timm.data import create_transform
    except ImportError as exc:
        raise RuntimeError(
            "MambaVision 需要安装 timm、torchvision、einops"
        ) from exc

    model = AutoModelForImageClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        trust_remote_code=True,
    )
    transform = create_transform(
        input_size=(3, 256, 256),
        is_training=False,
        mean=tuple(model.config.mean),
        std=tuple(model.config.std),
        crop_mode=model.config.crop_mode,
        crop_pct=model.config.crop_pct,
    )
    return model, transform, None




def forward(model, pixel_values, device, extra):
    output = model(tensor=pixel_values)
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict):
        return output["logits"]
    return output


# ===== 2. 加载模型和 ImageNet-1K validation =====
device = _select_torch_device(torch)
print(f"使用设备: {device}")
print(f"模型: {MODEL_ID}")
print("数据集: ImageNet-1K validation")

model, transform, extra = load_model_and_transform()
model = model.to(device).eval()

dataset = ImageNetValidationDataset(transform)
num_labels = getattr(getattr(model, "config", None), "num_labels", 1000)
if num_labels != 1000:
    raise ValueError(f"模型分类头应输出 1000 类，实际为 {num_labels} 类")
dataloader = _test_record.loader(DataLoader, 
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
    persistent_workers=NUM_WORKERS > 0,
)

parameter_count = (
    sum(parameter.numel() for parameter in model.parameters())
)
print(f"验证图片数量: {len(dataset)}")
print(f"模型参数量: {parameter_count / 1_000_000:.2f} M")
print(f"batch size: {BATCH_SIZE}")

warmup = dataset[0][0].unsqueeze(0).repeat(BATCH_SIZE, 1, 1, 1)
warmup = warmup.to(device)
with torch.inference_mode():
    for _ in range(WARMUP_STEPS):
        forward(model, warmup, device, extra)
torch.npu.synchronize()
torch.npu.reset_peak_memory_stats()
del warmup

# ===== 3. 评测 Top-1、Top-5 和推理时间 =====
correct_top1 = 0
correct_top5 = 0
gpu_events = []
wall_start = time.perf_counter()

with torch.inference_mode():
    for batch_index, (pixel_values, labels) in enumerate(dataloader, start=1):
        _test_record.before_batch(locals())
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        start_event = torch.npu.Event(enable_timing=True)
        end_event = torch.npu.Event(enable_timing=True)
        start_event.record()
        logits = forward(model, pixel_values, device, extra)
        end_event.record()
        gpu_events.append((start_event, end_event))

        top5_indices = logits.topk(k=5, dim=1).indices
        correct_top1 += top5_indices[:, :1].eq(labels.unsqueeze(1)).sum().item()
        correct_top5 += top5_indices.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

        if batch_index % 100 == 0:
            print(f"已处理: {min(batch_index * BATCH_SIZE, len(dataset))}/{len(dataset)}")
        _test_record.capture(locals())

torch.npu.synchronize()
forward_seconds = sum(
    start.elapsed_time(end) for start, end in gpu_events
) / 1000
peak_allocated = torch.npu.max_memory_allocated()
peak_reserved = torch.npu.max_memory_reserved()

wall_seconds = time.perf_counter() - wall_start
image_count = len(dataset)
top1_accuracy = correct_top1 / image_count * 100
top5_accuracy = correct_top5 / image_count * 100
average_forward_ms = forward_seconds / image_count * 1000
model_fps = image_count / forward_seconds
end_to_end_ms = wall_seconds / image_count * 1000
end_to_end_fps = image_count / wall_seconds

print("\n" + "=" * 68)
print(f"{MODEL_ID} - ImageNet-1K validation 评测结果")
print("=" * 68)
print(f"Top-1 accuracy: {top1_accuracy:.2f}%")
print(f"Top-5 accuracy: {top5_accuracy:.2f}%")
print(f"纯模型平均推理时间: {average_forward_ms:.3f} ms/image")
print(f"纯模型吞吐量: {model_fps:.2f} images/s")
print(f"端到端平均时间: {end_to_end_ms:.3f} ms/image")
print(f"端到端吞吐量: {end_to_end_fps:.2f} images/s")
if peak_allocated is not None:
    print(f"峰值已分配显存: {peak_allocated / 1024**3:.3f} GiB")
    print(f"峰值保留显存: {peak_reserved / 1024**3:.3f} GiB")

result = {
    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "model_id": MODEL_ID,
    "model_path": str(MODEL_DIR),
    "script_path": str(Path(__file__).resolve()),
    "dataset": {
        "name": "ImageNet-1K val",
        "path": str(DATASET_DIR),
        "image_count": image_count,
    },
    "environment": {
        "device": (
            torch.npu.get_device_name(device)
        ),
        "precision": "FP32",
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "warmup_steps": WARMUP_STEPS,
    },
    "accuracy": {
        "image_count": image_count,
        "top1_pct": round(top1_accuracy, 4),
        "top5_pct": round(top5_accuracy, 4),
    },
    "timing": {
        "model_latency_ms_per_image": round(average_forward_ms, 4),
        "model_throughput_images_per_second": round(model_fps, 4),
        "end_to_end_latency_ms_per_image": round(end_to_end_ms, 4),
        "end_to_end_throughput_images_per_second": round(end_to_end_fps, 4),
    },
    "memory": {
        "peak_allocated_gib": (
            round(peak_allocated / 1024**3, 4)
            if peak_allocated is not None
            else None
        ),
        "peak_reserved_gib": (
            round(peak_reserved / 1024**3, 4)
            if peak_reserved is not None
            else None
        ),
    },
}

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
RESULTS_PATH.write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(f"评测结果已更新: {RESULTS_PATH}")

_test_record.finish(globals())
