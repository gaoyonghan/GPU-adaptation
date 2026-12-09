#!/usr/bin/env python3
import argparse, concurrent.futures, fcntl, hashlib, os, time
from pathlib import Path
from urllib.request import Request, urlopen

REVISION="ecab7935ec1df4243f7832b87df94b4cd1530502"
REPO="dima806/man_woman_face_image_detection"
FILES={'config.json': (724, '9a13696dc4997aa5028ab3f52a2fac8c49a1d7b4109dea4e9bb1c1ece683c9ff'), 'preprocessor_config.json': (325, 'a34861a24e781942424ad790b82bc99348404a2e64ea882de88c40905851698d'), 'model.safetensors': (343223968, '90a5f09dfa56d4b30ecd35e061c7dea80d5ac10f60fd639de2654825a5b9aee8')}
MODEL_DIR=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024**2),b""):h.update(b)
    return h.hexdigest()

def verified(path,size,sha):
    return path.is_file() and path.stat().st_size==size and digest(path)==sha

def main():
    p=argparse.ArgumentParser(description="Download and verify pinned man_woman_face_image_detection model.")
    p.add_argument("--endpoint",default=os.environ.get("HF_ENDPOINT","https://hf-mirror.com"))
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    root=MODEL_DIR/"weights";root.mkdir(parents=True,exist_ok=True)
    (MODEL_DIR/"result").mkdir(parents=True,exist_ok=True)
    with (MODEL_DIR/"result/download.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name,(size,sha) in FILES.items():
            path=root/name
            if path.exists():
                if not verified(path,size,sha):raise ValueError(f"Existing file failed verification: {path}")
                print("Verified existing",name,flush=True);continue
            if args.verify_only:raise FileNotFoundError(path)
            url=f"{args.endpoint.rstrip('/')}/{REPO}/resolve/{REVISION}/{name}?download=true"
            if name!="model.safetensors":
                with urlopen(Request(url,headers={"User-Agent":"huggingface_hub/0.36.2"}),timeout=60) as r:data=r.read()
                tmp=path.with_suffix(".partial");tmp.write_bytes(data)
                if not verified(tmp,size,sha):raise ValueError("Config verification failed")
                os.replace(tmp,path);print("Verified",name,flush=True);continue
            chunks=root/".weight-download";chunks.mkdir(exist_ok=True)
            step=64*1024**2
            segments=[(start,min(start+step-1,size-1)) for start in range(0,size,step)]
            def fetch(pair):
                start,end=pair;dest=chunks/str(start)
                if dest.exists():
                    if dest.stat().st_size!=end-start+1:raise ValueError("Invalid existing segment")
                    return
                for attempt in range(6):
                    try:
                        req=Request(url,headers={"User-Agent":"huggingface_hub/0.36.2","Range":f"bytes={start}-{end}"})
                        with urlopen(req,timeout=90) as resp:
                            if resp.status!=206 or resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                                raise ValueError("Unexpected HTTP byte range")
                            part=dest.with_suffix(".partial")
                            with part.open("wb") as f:
                                for b in iter(lambda:resp.read(4*1024**2),b""):f.write(b)
                        if part.stat().st_size!=end-start+1:raise ValueError("Incomplete byte range")
                        os.replace(part,dest);print(f"Downloaded segment {start}-{end}",flush=True);return
                    except Exception as error:
                        print(f"Retry segment {start}, attempt {attempt+1}: {type(error).__name__}",flush=True)
                        time.sleep(min(2**attempt,16))
                raise RuntimeError(f"Failed segment {start}")
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(fetch,segments))
            tmp=root/(name+".partial")
            with tmp.open("wb") as out:
                for start,end in segments:
                    with (chunks/str(start)).open("rb") as f:
                        for b in iter(lambda:f.read(8*1024**2),b""):out.write(b)
            if not verified(tmp,size,sha):raise ValueError("Merged checkpoint failed verification")
            os.replace(tmp,path)
            for start,end in segments:(chunks/str(start)).unlink()
            chunks.rmdir()
            print("Verified",name,size,sha,flush=True)
        (root/"SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for name,(_,sha) in FILES.items()))

if __name__=="__main__":main()
