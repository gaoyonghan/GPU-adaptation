"""Model-local native inference and optional unified scoring."""
import argparse,json,subprocess,sys,os
from pathlib import Path
from output_format import complete_manifest
TASK=Path(__file__).resolve().parents[4]
def main():
    p=argparse.ArgumentParser()
    for n in ["model-dir","dataset","output"]:p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--device",required=True)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--evaluate",action="store_true")
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args();local=Path(__file__).parent
    config=json.loads((local/"model_config.json").read_text())
    deps=TASK/"zhangqiao/environment/deps"
    env=dict(os.environ)
    if a.device.startswith("mlu"):
        env["PYTHONPATH"]=str(deps)+os.pathsep+os.environ.get("PYTHONPATH","")
    if not a.prepare_only:
        cmd=[sys.executable,"-B",str(local/"predict.py"),"--dataset",str(a.dataset),"--output",str(a.output),"--device",a.device]
        if config["task"]=="pose":
            cmd+=["--model-dir",str(a.model_dir),"--max-images",str(a.limit),"--batch-size",str(a.batch_size)]
        else:
            if a.batch_size!=1:raise ValueError("Matching batch size must be 1 image pair")
            cmd+=["--model",str(a.model_dir),"--limit-pairs",str(a.limit)]
        subprocess.run(cmd,check=True,env=env)
    complete_manifest(a.output,"prepared_existing" if a.prepare_only else "native_inference",not a.prepare_only)
    if a.evaluate:
        subprocess.run([sys.executable,"-B",str(TASK/"evaluate.py"),"--run-dir",str(a.output.resolve()),"--dataset",str(a.dataset)],check=True,env=env)
if __name__=="__main__":main()
