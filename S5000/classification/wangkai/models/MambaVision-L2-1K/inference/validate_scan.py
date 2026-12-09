import ast,json,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from einops import rearrange,repeat
from selective_scan_musa import selective_scan_fn
import torch_musa

HERE=Path(__file__).resolve().parent
source=(HERE/"upstream/selective_scan_interface_v2.2.4.py").read_text()
tree=ast.parse(source)
node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="selective_scan_ref")
exec(compile(ast.Module(body=[node],type_ignores=[]),str(HERE/"upstream/selective_scan_interface_v2.2.4.py"),"exec"))
torch.set_num_threads(8)
torch.manual_seed(20261205)
results=[]
with torch.inference_mode():
    for length in (1,7,49,196):
        for gated in (False,True):
            b,d,n=2,32,16
            args=[torch.randn(b,d,length),torch.randn(b,d,length)*0.5-3,
                  -torch.exp(torch.randn(d,n)),torch.randn(b,n,length),torch.randn(b,n,length),torch.randn(d)]
            kw=dict(delta_bias=torch.randn(d),delta_softplus=True,return_last_state=True,
                    z=torch.randn(b,d,length) if gated else None)
            ref=selective_scan_ref(*args,**kw)
            for device in ("cpu","musa:0"):
                pred=selective_scan_fn(*[a.to(device) for a in args],
                                     **{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in kw.items()})
                err=[]
                for got,want in zip(pred,ref):
                    got=got.cpu()
                    torch.testing.assert_close(got,want,rtol=5e-5,atol=5e-5)
                    err.append(float((got-want).abs().max()))
                results.append(dict(length=length,gated=gated,device=device,max_abs_errors=err))
out=HERE.parent/"result/scan_validation.json"
out.write_text(json.dumps(dict(passed=True,rtol=5e-5,atol=5e-5,cases=results),indent=2))
print("Passed",len(results),"CPU/MUSA vs upstream sequential reference cases; max abs:",max(max(x["max_abs_errors"]) for x in results))
