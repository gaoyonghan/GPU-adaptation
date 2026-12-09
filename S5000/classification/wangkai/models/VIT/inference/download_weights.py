import hashlib,os,time
from pathlib import Path
from urllib.request import Request,urlopen
ROOT=Path(__file__).resolve().parents[1]
NAME="vit_b_16-c867db91.pth"
URL="https://download.pytorch.org/models/"+NAME
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(8*1024**2),b""):h.update(b)
 return h.hexdigest()
def main():
 folder=ROOT/"weights";folder.mkdir(parents=True,exist_ok=True)
 path=folder/NAME; manifest=folder/"SHA256SUMS"
 if path.exists():
  digest=sha(path)
  if digest!="c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9":raise ValueError("Official checkpoint hash prefix mismatch")
  if manifest.exists() and manifest.read_text().split()[0]!=digest:raise ValueError("Stored full SHA mismatch")
  print("Verified",NAME,digest,flush=True)
 else:
  part=folder/(NAME+".partial")
  for attempt in range(5):
   try:
    offset=part.stat().st_size if part.exists() else 0
    headers={"User-Agent":"torchvision"}
    if offset:headers["Range"]=f"bytes={offset}-"
    with urlopen(Request(URL,headers=headers),timeout=90) as response:
     with part.open("ab" if offset and response.status==206 else "wb") as f:
      for block in iter(lambda:response.read(4*1024**2),b""):f.write(block)
    digest=sha(part)
    if digest!="c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9":raise ValueError("Official checkpoint hash prefix mismatch")
    os.replace(part,path);print("Downloaded",NAME,path.stat().st_size,digest,flush=True);break
   except OSError as e:
    print("Download retry",attempt+1,type(e).__name__,flush=True);time.sleep(2)
  else:raise RuntimeError("Download failed")
 manifest.write_text(f"{digest}  {NAME}\n")
if __name__=="__main__":main()
