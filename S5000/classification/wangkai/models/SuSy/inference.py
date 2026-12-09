#!/usr/bin/env python3
import argparse,collections,hashlib,io,json,os,subprocess,sys,tempfile,traceback,zipfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
sys.dont_write_bytecode=True
MODEL_DIR=Path(__file__).resolve().parent
PROJECT_DIR=MODEL_DIR.parents[3]
sys.path.insert(0,str(MODEL_DIR/"inference"))
from run_record import capture_output,resolve_result_dir,timestamp,update_status,write_json
from susy_runtime import patches,CLASSES,QUALIFICATION
from output_format import score_run
import torch
from PIL import Image
from importlib.metadata import version
REVISION="78b4dabc543efb84384aa5605f93063c2d1b45fe"

def execute(a,r):
    subprocess.run([sys.executable,"-I","-B",str(MODEL_DIR/"inference/download_weights.py")],check=True)
    import torch_musa
    if a.device!="musa:0" or not torch.musa.is_available() or torch.musa.device_count()!=1:
        raise ValueError("Select exactly one physical GPU with MUSA_VISIBLE_DEVICES and use musa:0")
    torch.backends.musa.matmul.allow_tf32=False
    torch.backends.mudnn.allow_tf32=False
    snap=json.loads((MODEL_DIR/"inference/dataset_snapshot.json").read_text())
    started=perf_counter();h=hashlib.sha256()
    with a.input.open("rb") as f:
        for b in iter(lambda:f.read(16*1024**2),b""):h.update(b)
    if a.input.stat().st_size!=snap["size"] or h.hexdigest()!=snap["sha256"]:raise ValueError("Synthbuster ZIP integrity failure")
    groups=collections.defaultdict(list)
    for n in snap["images"]:groups[Path(n).parts[1]].append(n)
    if len(groups)!=9 or any(len(x)!=1000 for x in groups.values()):raise ValueError("Expected 9 sources x 1000 images")
    names=[groups[g][i] for i in range(1000) for g in sorted(groups)]
    if a.limit is not None:
        if a.limit>9000:raise ValueError("--limit exceeds 9000")
        names=names[:a.limit]
    manifest=dict(dataset="Synthbuster",split="synthetic_only",qualification=QUALIFICATION,
        archive_sha256=snap["sha256"],samples=[dict(sample_id=n,label=1,generator=Path(n).parts[1]) for n in names])
    gt=r/"ground_truth_manifest.json";write_json(gt,manifest)
    dataset=SimpleNamespace(samples=[(n,1) for n in names],revision="local_sha256_snapshot",
        split="synthetic_only",label_path=gt,manifest_sha256=hashlib.sha256(gt.read_bytes()).hexdigest())
    config=SimpleNamespace(num_labels=2,id2label={0:"authentic",1:"synthetic"})
    preparation_seconds=perf_counter()-started
    model=torch.jit.load(str(MODEL_DIR/"weights/SuSy.pt"),map_location="cpu").eval()
    counts=collections.defaultdict(lambda:dict(images=0,detected=0))
    forward_seconds=0.;patch_count=0;detected=0
    torch.musa.reset_peak_memory_stats()
    started=perf_counter()
    update_status(r,phase="inference",total_images=len(names),completed_images=0)
    with zipfile.ZipFile(a.input) as archive,(r/"predictions.jsonl.partial").open("w") as out:
        for index,n in enumerate(names):
            with archive.open(n) as stream:
                with Image.open(stream) as image: x,coords=patches(image)
            if index==0:
                with torch.inference_mode():cpu=model(x)
                model=model.to(a.device)
                with torch.inference_mode():gpu=model(x.to(a.device)).cpu()
                torch.testing.assert_close(gpu,cpu,rtol=1e-3,atol=1e-4)
                write_json(r/"runtime_validation.json",dict(passed=True,cpu_musa_max_abs=float((gpu-cpu).abs().max()),rtol=1e-3,atol=1e-4))
            outputs=[]
            with torch.inference_mode():
                for chunk in x.split(a.batch_size):
                    chunk=chunk.to(a.device)
                    torch.musa.synchronize();t=perf_counter()
                    pred=model(chunk)
                    torch.musa.synchronize();forward_seconds+=perf_counter()-t
                    outputs.append(pred.cpu().float())
            probabilities=torch.cat(outputs)
            if probabilities.shape!=(len(x),6) or not probabilities.isfinite().all() or probabilities.min()<-1e-6 or probabilities.max()>1.000001:
                raise ValueError("Expected native six-class probabilities")
            if not torch.allclose(probabilities.sum(1),torch.ones(len(x)),atol=1e-4):raise ValueError("Native outputs not normalized probabilities")
            mean=probabilities.mean(0)
            real=float(mean[0]);fake=float(mean[1:].sum())
            label=int(fake>real);rank=[label,1-label]
            scores=[real,fake]
            row=dict(image=n,ground_truth_id=1,generator=Path(n).parts[1],
                top2=[dict(id=i,label=config.id2label[i],score=scores[i]) for i in rank],
                native_classes=CLASSES,patch_coordinates=coords,patch_probabilities=probabilities.tolist(),
                mean_native_probabilities=mean.tolist(),synthetic_probability=fake)
            out.write(json.dumps(row,allow_nan=False)+"\n")
            detected+=label;patch_count+=len(x)
            c=counts[Path(n).parts[1]];c["images"]+=1;c["detected"]+=label
            if (index+1)%100==0 or index+1==len(names):
                out.flush();print(f"Processed {index+1}/{len(names)}",flush=True)
                update_status(r,completed_images=index+1)
    (r/"predictions.jsonl.partial").rename(r/"predictions.jsonl")
    elapsed=perf_counter()-started
    update_status(r,phase="scoring")
    scored=score_run(r,dataset,config,PROJECT_DIR,dict(entry_point=str(MODEL_DIR/"inference.py"),
        visible_gpu_count=1,device=a.device,precision="float32",checkpoint_revision=REVISION,
        native_output_classes=CLASSES,image_aggregation="mean across up to 5 contrast patches, synthetic=sum classes 1..5"))
    assert abs(scored["metrics"]["top1_accuracy"]-detected/len(names))<1e-12
    summary=dict(model="HPAI-BSC/SuSy",checkpoint_revision=REVISION,images=len(names),available_images=9000,
        qualification=QUALIFICATION,synthetic_detected=detected,synthetic_recall=detected/len(names),
        by_generator={k:dict(**v,synthetic_recall=v["detected"]/v["images"]) for k,v in counts.items()},
        false_positive_rate=None,specificity=None,roc_auc=None,full_binary_evaluation=False,
        device=a.device,device_name=torch.musa.get_device_name(),visible_gpu_count=1,
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),precision="float32",tf32_enabled=False,
        patch_size=224,maximum_patches_per_image=5,patch_batch_size=a.batch_size,patches=patch_count,
        forward_seconds=forward_seconds,elapsed_seconds=elapsed,images_per_second=len(names)/elapsed,
        timing_note="Synchronized forward timing excludes CPU/MUSA validation; elapsed includes validation, decode, contrast ranking and outputs; integrity checks and scoring excluded.",
        dataset_preparation_seconds=preparation_seconds,peak_allocated_gib=torch.musa.max_memory_allocated()/1024**3,
        versions={k:version(k) for k in ["torch","torch-musa","torchvision","scikit-image","numpy","Pillow"]},
        metrics="standardized_classification/metrics.json")
    write_json(r/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description="SuSy synthetic-only Synthbuster detection and public scoring, one MUSA GPU")
    p.add_argument("--input",type=Path,default=PROJECT_DIR/"dataset/synthbuster_eval/synthbuster.zip")
    p.add_argument("--result-dir",type=Path,default=MODEL_DIR/"result")
    p.add_argument("--device",default="musa:0")
    p.add_argument("--batch-size",type=int,default=5,help="Patch batch size, up to five patches per image")
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.batch_size<1 or a.limit is not None and a.limit<1:p.error("Positive batch size and limit required")
    root=resolve_result_dir(MODEL_DIR,a.result_dir);root.mkdir(parents=True,exist_ok=True)
    r=Path(tempfile.mkdtemp(prefix="smoke_" if a.limit else "synthbuster_",dir=root))
    write_json(r/"run_record.json",dict(model="HPAI-BSC/SuSy",argv=sys.argv,python=sys.executable,
        pid=os.getpid(),started_at=timestamp(),musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES")))
    update_status(r,state="running",phase="preparation",completed_images=0)
    with capture_output(r):
        print("Results:",r,flush=True)
        try:execute(a,r)
        except KeyboardInterrupt:
            update_status(r,state="interrupted",exit_code=130);return 130
        except Exception as e:
            traceback.print_exc();update_status(r,state="failed",error=str(e),exit_code=1);return 1
        update_status(r,state="completed",phase="completed",exit_code=0,finished_at=timestamp())
    return 0
if __name__=="__main__":raise SystemExit(main())
