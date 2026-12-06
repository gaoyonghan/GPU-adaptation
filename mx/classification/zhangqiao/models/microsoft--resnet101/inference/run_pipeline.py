"""Model-local native inference, standard output completion, optional company scoring."""
import argparse
import subprocess
import sys
sys.dont_write_bytecode=True
from pathlib import Path
TASK=next(parent for parent in Path(__file__).resolve().parents if (parent / "evaluate.py").is_file())
sys.path.insert(0,str(TASK))
from output_format import complete_manifest
from evaluate import read

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",required=True)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--evaluate",action="store_true")
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args()
    if not a.prepare_only:
        subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("predict.py")),
            "--model-dir",str(a.model_dir),"--dataset",str(a.dataset),"--output",str(a.output),
            "--device",a.device,"--batch-size",str(a.batch_size),"--limit",str(a.limit)],check=True)
    complete_manifest(a.output,"prepared_existing" if a.prepare_only else "native_inference",not a.prepare_only)
    if a.evaluate:
        # Absolute --run-dir keeps the supplied company evaluator unchanged,
        # including its original relative-path resolution implementation.
        subprocess.run([sys.executable,"-B",str(TASK/"evaluate.py"),"--run-dir",str(a.output.resolve())],check=True)
    print("Standardized inference output: "+str(a.output/"inference_output.json"),flush=True)

if __name__=="__main__":main()
