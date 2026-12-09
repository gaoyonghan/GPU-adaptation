"""One-image CPU-sequential vs MUSA-prefix full-network validation."""
import ast,csv,json
from pathlib import Path
import torch
import torch.nn.functional as F
from einops import rearrange,repeat
import torch_musa
from PIL import Image
from mambavision_runtime import MambaForImageClassification,MambaImageProcessor
from selective_scan_musa import selective_scan_fn

HERE=Path(__file__).resolve().parent
MODEL=HERE.parent
torch.backends.musa.matmul.allow_tf32=False
torch.backends.mudnn.allow_tf32=False
torch.set_num_threads(8)
torch.manual_seed(20261205)
source=(HERE/"upstream/selective_scan_interface_v2.2.4.py").read_text()
tree=ast.parse(source)
node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="selective_scan_ref")
exec(compile(ast.Module(body=[node],type_ignores=[]),"<upstream-selective-scan-ref>","exec"))
dataset=MODEL.parents[3]/"dataset/imagenet-1k"
row=next(csv.DictReader((dataset/"hf_labels.csv").open()))
processor=MambaImageProcessor.from_pretrained(MODEL/"weights")
with Image.open(dataset/"val"/row["file_name"]) as image:
    pixels=processor(images=image.convert("RGB"))["pixel_values"]
model,_=MambaForImageClassification.from_pretrained(MODEL/"weights")
model.eval()
# All mixer classes share the original module globals.
mixers=[x for x in model.modules() if type(x).__name__=="MambaVisionMixer"]
assert len(mixers)>0
namespace=mixers[0].forward.__globals__
with torch.inference_mode():
    namespace["selective_scan_fn"]=selective_scan_ref
    reference=model(pixel_values=pixels).logits
    namespace["selective_scan_fn"]=selective_scan_fn
    cpu_prefix=model(pixel_values=pixels).logits
    torch.testing.assert_close(cpu_prefix,reference,rtol=5e-4,atol=5e-4)
    model.to("musa:0")
    actual=model(pixel_values=pixels.to("musa:0")).logits.cpu()
    torch.testing.assert_close(actual,reference,rtol=1e-4,atol=1e-4)
    ref_top=reference.topk(5).indices.tolist()
    actual_top=actual.topk(5).indices.tolist()
    assert ref_top==actual_top
report=dict(passed=True,image=row["file_name"],ground_truth=int(row["class_id"]),
            strict_checkpoint_load=True,mixer_count=len(mixers),
            cpu_prefix_vs_cpu_sequential_max_abs=float((cpu_prefix-reference).abs().max()),
            musa_prefix_vs_cpu_sequential_max_abs=float((actual-reference).abs().max()),
            cpu_musa_tolerance=dict(rtol=1e-4,atol=1e-4),
            matching_top5=ref_top,model_parameters=sum(x.numel() for x in model.parameters()))
(MODEL/"result/model_validation.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
