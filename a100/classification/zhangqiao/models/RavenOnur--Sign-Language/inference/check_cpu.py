"""Optional correctness check; not part of the benchmark timing."""
import sys
sys.dont_write_bytecode=True
import json,csv
from pathlib import Path
import torch,numpy as np
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForImageClassification
m=Path(__file__).resolve().parents[1]
torch.set_num_threads(8)
processor=AutoImageProcessor.from_pretrained(m/"weights",local_files_only=True,use_fast=False)
model=AutoModelForImageClassification.from_pretrained(m/"weights",local_files_only=True).eval()
images=[]
with Path("/dataset/sign_mnist_test.csv").open() as f:
 reader=csv.reader(f);next(reader)
 for i,row in enumerate(reader):
  if i==32:break
  images.append(Image.fromarray(np.asarray([int(v) for v in row[1:]],dtype=np.uint8).reshape(28,28)).convert("RGB"))
with torch.inference_mode():
 logits=model(**processor(images,return_tensors="pt")).logits
 scores,ranking=logits.topk(5,dim=1)
baseline=json.loads((m/"result/run_001/predictions.json").read_text())[:32]
top1=sum(r["prediction"]!=k[0] for r,k in zip(baseline,ranking.tolist()))
top5=sum(r["topk"]!=k for r,k in zip(baseline,ranking.tolist()))
delta=max(abs(a-b) for r,values in zip(baseline,scores.tolist()) for a,b in zip(r["scores"],values))
report=dict(samples=32,top1_mismatches=top1,top5_order_mismatches=top5,max_top5_logit_abs_difference=delta,scope="CPU comparison of first full-batch samples; not a CPU benchmark or full-dataset cross-platform equivalence proof")
(m/"result/run_001/cpu_check.json").write_text(json.dumps(report,indent=2)+"\n")
print(report,flush=True)
assert top1==top5==0 and delta<0.001,"CPU/MLU discrepancy requires investigation"
