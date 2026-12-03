import os, sys, glob, time, yaml, importlib.metadata
from types import ModuleType
import torch, torch_musa

fake_tv, fake_ops = ModuleType("torchvision"), ModuleType("torchvision.ops")
fake_tv.__version__ = "0.16.0"

def musa_nms(boxes, scores, iou_thres):
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)
    x1, y1, x2, y2 = boxes.unbind(1)
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1: break
        xx1, yy1 = torch.max(x1[i], x1[order[1:]]), torch.max(y1[i], y1[order[1:]])
        xx2, yy2 = torch.min(x2[i], x2[order[1:]]), torch.min(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
        order = order[(iou <= iou_thres).nonzero(as_tuple=False).squeeze(1) + 1]
    return torch.tensor(keep, dtype=torch.int64, device=boxes.device)

fake_ops.nms, fake_tv.ops = musa_nms, fake_ops
sys.modules["torchvision"], sys.modules["torchvision.ops"] = fake_tv, fake_ops
_orig_ver = importlib.metadata.version
importlib.metadata.version = lambda p: "0.16.0" if p == "torchvision" else _orig_ver(p)
import ultralytics.utils.torch_utils as tu
import ultralytics.engine.validator as vm
import ultralytics.engine.predictor as pm
from ultralytics import YOLO

tu.select_device = vm.select_device = pm.select_device = lambda *a, **k: torch.device("musa:0")

BASE = os.path.dirname(os.path.abspath(__file__))
YAML_P = os.path.join(BASE, "images", "hardhat_val", "dataset.yaml")
RES_DIR = os.path.join(BASE, "results")

def main():
    dev = torch.device("musa:0")
    dev_name = torch.musa.get_device_name(0)
    with open(YAML_P) as f: cfg = yaml.safe_load(f)
    ready_dir = os.path.join(BASE, "images", "hardhat_val", "extracted_valid", "yolo_ready")
    if os.path.exists(ready_dir): cfg["path"] = ready_dir
    with open(YAML_P, "w") as f: yaml.dump(cfg, f, sort_keys=False)

    model = YOLO(os.path.join(BASE, "model", "best.pt")).to(dev)
    metrics = model.val(data=YAML_P, split="val", imgsz=640, batch=1, device="musa:0",
                        amp=False, project=RES_DIR, name="s5000_val", exist_ok=True, plots=True)

    imgs = glob.glob(os.path.join(cfg["path"], "images", "*.jpg"))
    n_img = len(imgs) if imgs else 100
    net, dummy = model.model.to(dev).eval(), torch.randn(1, 3, 640, 640, device=dev)

    with torch.no_grad():
        for _ in range(20): net(dummy)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_img):
            net(dummy)
            torch.musa.synchronize()
        avg_ms = (time.perf_counter() - t0) / n_img * 1000.0

    txt = (f"\n{'='*60}\nS5000 模型评测结果汇总\n{'-'*60}\n"
           f"模型名称                 : keremberke/yolov8n-hard-hat-detection\n"
           f"评测设备                 : {dev_name} (MUSA)\n"
           f"评测数据集               : Hard Hat Workers (共 {n_img} 张图)\n"
           f"AP (mAP@0.50:0.95)       : {metrics.box.map:.6f}\n"
           f"AP50 (mAP@0.50)          : {metrics.box.map50:.6f}\n"
           f"平均前向推理耗时(ms/图)  : {avg_ms:.2f} ms/图 (验证器统计: {metrics.speed['inference']:.2f} ms/图)\n"
           f"{'='*60}\n")
    print(txt)
    with open(os.path.join(RES_DIR, "s5000_metrics_summary.txt"), "w") as f: f.write(txt)

if __name__ == "__main__":
    main()
