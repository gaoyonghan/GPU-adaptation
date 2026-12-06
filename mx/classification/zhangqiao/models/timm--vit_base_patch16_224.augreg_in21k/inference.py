#!/usr/bin/env python3
"""Public model entry: complete inference on CUDA/A100 or Cambricon MLU."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
sys.dont_write_bytecode=True
import tempfile
import uuid
import fcntl
from datetime import datetime
from time import perf_counter

def native_available(kind):
    if importlib.util.find_spec("torch") is None:return False
    if kind=="mlu" and importlib.util.find_spec("torch_mlu") is None:return False
    code="import torch; "
    if kind=="mlu":code+="import torch_mlu; print(int(torch.mlu.is_available()))"
    else:code+="print(int(torch.cuda.is_available()))"
    r=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True)
    return r.returncode==0 and r.stdout.strip().endswith("1")

def main():
    model=Path(__file__).resolve().parent
    task=next(parent for parent in model.parents if (parent/"evaluate.py").is_file())
    environment=(model.parent.parent if model.parent.name=="models" else model.parent)/"environment"
    runtime=json.loads((environment/"runtime.json").read_text())
    config=json.loads((model/"inference/model_config.json").read_text())
    shared=task.parent/"dataset"
    if not shared.exists():shared=task.parent/"Datasets"
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--device",default="auto",help="auto, mlu:N, cuda:N")
    p.add_argument("--runtime",choices=("auto","native","docker"),default="auto")
    p.add_argument("--image",help="Override the selected hardware's Docker image")
    p.add_argument("--dataset",type=Path,default=shared/config["dataset_name"])
    p.add_argument("--weights",type=Path,default=model/"weights")
    p.add_argument("--output-root","--output",dest="output_root",type=Path,default=Path("result/run_001"),
                   help="Run directory; relative to this model folder")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--max-images","--limit",dest="limit",type=int,default=0)
    p.add_argument("--phase",choices=("smoke","full"))
    p.add_argument("--card",type=int,help="Optional physical card index; --device cuda:N/ mlu:N is preferred")
    p.add_argument("--evaluate",action="store_true",help="After inference call the supplied company evaluate.py --run-dir")
    p.add_argument("--show-command",action="store_true",help="Print the actual command without inference")
    p.add_argument("--prepare-only",action="store_true",help="Validate existing standard outputs and produce completion manifest, without inference")
    if (model/"inference/compare_results.py").is_file():
        p.add_argument("--compare-existing",action="store_true")
    p.set_defaults(compare_existing=False)
    a=p.parse_args()
    if a.batch_size<=0 or a.limit<0 or (a.card is not None and a.card<0):p.error("Invalid batch size, image limit or card index")
    if a.phase=="smoke" and a.limit==0:a.limit=10
    if a.phase=="full" and a.limit>0:p.error("--phase full requires --max-images 0")
    phase="smoke" if a.limit else "full"
    if a.compare_existing and (not a.evaluate or a.prepare_only):p.error("--compare-existing requires fresh inference with --evaluate")
    request=a.device
    if request=="auto":
        if Path("/dev/nvidia0").exists() or native_available("cuda"):request="cuda:0"
        elif Path("/dev/cambricon_dev0").exists():request="mlu:0"
        else:p.error("Cannot auto-detect hardware; specify --device cuda:0 or mlu:0 and its environment")
    match=re.fullmatch(r"(cuda|mlu)(?::([0-9]+))?",request)
    if not match:p.error("--device must be auto, cuda:N, or mlu:N")
    kind=match.group(1);card=int(match.group(2) or 0)
    if a.card is not None:
        if a.device!="auto" and match.group(2) is not None and card!=a.card:p.error("--device and --card disagree")
        card=a.card
    native=a.runtime=="native" or (a.runtime=="auto" and native_available(kind))
    image=a.image or runtime["images"][kind]
    weights,dataset=a.weights.resolve(),a.dataset.resolve()
    target=(a.output_root if a.output_root.is_absolute() else model/a.output_root).resolve()
    result=(model/"result").resolve()
    if target==result or not target.is_relative_to(result):p.error("--output-root must be a run directory inside this model's result/")
    if not a.show_command and not a.prepare_only:
        for rel in config["required_weights"]:
            if not (weights/rel).is_file():p.error("Missing weight/config: "+str(weights/rel))
        for rel in config["dataset_required"]:
            if not (dataset/rel).exists():p.error("Missing dataset input: "+str(dataset/rel))
    temporary=None
    if a.show_command or a.prepare_only:output=target
    else:
        temporary=tempfile.TemporaryDirectory(prefix=".inference-",dir=model)
        output=Path(temporary.name)/"run"
    pipeline=model/"inference/run_pipeline.py"
    options=["--batch-size",str(a.batch_size),"--limit",str(a.limit),"--device",kind+":"+str(card if native else 0)]
    if a.evaluate:options.append("--evaluate")
    if a.prepare_only:options.append("--prepare-only")
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    if native:
        command=[sys.executable,"-B",str(pipeline),"--model-dir",str(weights),
                 "--dataset",str(dataset),"--output",str(output),*options]
    else:
        command=["docker","run","--rm","--network","none","--shm-size","4g"]
        if kind=="cuda":command+=["--gpus",f"device={card}"]
        else:command+=["--device",f"/dev/cambricon_dev{card}:/dev/cambricon_dev0",
                       "--device","/dev/cambricon_ctl","--device",f"/dev/cambricon_ipcm{card}:/dev/cambricon_ipcm0"]
        command+=["--mount",f"type=bind,source={task},target=/project",
                  "--mount",f"type=bind,source={dataset},target=/dataset,readonly",
                  "--mount",f"type=bind,source={weights},target=/weights,readonly",
                  "--workdir","/project","-e","HF_HUB_OFFLINE=1","-e","TRANSFORMERS_OFFLINE=1",
                  "-e","PYTHONDONTWRITEBYTECODE=1","-e","PYTHONUNBUFFERED=1",
                  image,"python","-B",str(Path("/project")/pipeline.relative_to(task)),
                  "--model-dir","/weights","--dataset","/dataset","--output",
                  str(Path("/project")/output.relative_to(task)),*options]
    if a.show_command:
        print(json.dumps({"command":command,"output_root":str(target),"device":f"{kind}:{card}",
                          "runtime":"native" if native else "docker","phase":phase},indent=2))
        return 0
    lock=(model/".inference.lock").open("a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        if temporary:temporary.cleanup()
        p.error("Another inference is running for this model")
    if a.prepare_only:
        try:return subprocess.call(command,env=env)
        finally:lock.close()
    started=perf_counter()
    log=Path(temporary.name)/"inference.log"
    state={"state":"running","status":"running","task":"classification","model":config["model_id"],
           "device":f"{kind}:{card}","runtime":"native" if native else "docker",
           "phase":phase,"command":command,"output_root":str(target),
           "started_at":datetime.now().astimezone().isoformat()}
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    code=1
    try:
        print("Output: "+str(target),flush=True)
        with log.open("w") as stream:
            process=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
            try:
                for line in process.stdout:print(line,end="",flush=True);stream.write(line);stream.flush()
                code=process.wait()
            except BaseException:
                process.terminate();process.wait();raise
        if code!=0:raise RuntimeError(f"Inference/scoring process exited with code {code}")
        sys.path.insert(0,str(task))
        sys.path.insert(0,str(model/"inference"))
        from output_format import validate_run
        validate_run(output)
        manifest=json.loads((output/"inference_output.json").read_text())
        if manifest.get("state")!="completed" or manifest.get("task")!="classification":raise RuntimeError("Incomplete output manifest")
        if a.compare_existing:
            sys.path.insert(0,str(model/"inference"))
            from compare_results import compare_results
            comparison=compare_results(target,output)
            save(output/"comparison.json",comparison)
            if not comparison["matched"]:
                save(result/"last_comparison.json",comparison)
                raise RuntimeError("Results differ; previous run preserved")
        summary=output/"evaluation_summary.json"
        if summary.exists():
            data=json.loads(summary.read_text())
            if len(data["results"])!=len(manifest["bundles"]):raise RuntimeError("Evaluation summary coverage mismatch")
            for item,relative in zip(data["results"],manifest["bundles"]):
                if not (output/relative).resolve().is_relative_to(output):raise RuntimeError("Bundle outside run")
                item["bundle"]=str(target/relative)
            save(summary,data)
        state.update(state="completed",status="completed",return_code=0,
                     finished_at=datetime.now().astimezone().isoformat(),wall_seconds=perf_counter()-started)
        save(output/"status.json",state)
        shutil.copy2(log,output/"inference.log")
        target.parent.mkdir(parents=True,exist_ok=True)
        backup=target.with_name("."+target.name+"-previous-"+uuid.uuid4().hex)
        if target.exists():target.rename(backup)
        try:output.rename(target)
        except BaseException:
            if backup.exists():backup.rename(target)
            raise
        if backup.exists():shutil.rmtree(backup)
        return 0
    except Exception as exc:
        state.update(state="failed",status="failed",return_code=code or 1,reason=str(exc),
                     finished_at=datetime.now().astimezone().isoformat(),wall_seconds=perf_counter()-started)
        result.mkdir(parents=True,exist_ok=True)
        save(result/"last_attempt.status.json",state)
        if log.exists():shutil.copy2(log,result/"last_attempt.log")
        raise
    finally:
        temporary.cleanup();lock.close()

if __name__=="__main__":raise SystemExit(main())
