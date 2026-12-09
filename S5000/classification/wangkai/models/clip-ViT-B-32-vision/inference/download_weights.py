"""Download pinned upstream artifacts; derived CPU artifacts are built by inference.py."""
import argparse,hashlib,json,time,urllib.request
from pathlib import Path
W=Path(__file__).resolve().parent.parent/'weights'
SOURCES=[('Qdrant/clip-ViT-B-32-vision','e0c24ed0fa57fa3e4f97f30de74c51d944036ace','',['config.json','preprocessor_config.json','model.onnx']),('sentence-transformers/clip-ViT-B-32','327ab6726d33c0e22f920c83f2ff9e4bd38ca37f','text_encoder',['0_CLIPModel/'+x for x in ['config.json','preprocessor_config.json','model.safetensors','tokenizer_config.json','special_tokens_map.json','merges.txt','vocab.json']])]
def valid(p,entry):
 if not p.is_file() or p.stat().st_size!=entry['size']:return False
 lfs=entry.get('lfs');h=hashlib.sha256() if lfs else hashlib.sha1()
 if not lfs:h.update(f'blob {entry["size"]}\0'.encode())
 with p.open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()==(lfs['sha256'] if lfs else entry['blobId'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 for repo,rev,sub,files in SOURCES:
  out=W/sub;out.mkdir(parents=True,exist_ok=True)
  meta=json.loads((out/'source.json').read_text())
  assert meta['sha']==rev
  entries={x['rfilename']:x for x in meta['siblings']}
  for remote in files:
   dest=out/Path(remote).name;entry=entries[remote]
   if valid(dest,entry):print('Verified',str(dest.relative_to(W)),flush=True);continue
   if a.verify_only:raise ValueError('Missing or modified '+str(dest))
   url=f'https://huggingface.co/{repo}/resolve/{rev}/{remote}?download=true&nonce={time.time()}'
   temp=dest.with_name(dest.name+'.partial')
   try:
    with urllib.request.urlopen(url,timeout=120) as r,temp.open('wb') as f:
     while b:=r.read(4*1024*1024):f.write(b)
    if not valid(temp,entry):raise ValueError('Upstream checksum mismatch: '+remote)
    temp.replace(dest)
   except Exception as e:
    raise RuntimeError('Download failed for '+remote+' ('+type(e).__name__+')') from None
 print('All original upstream artifacts verified')
if __name__=='__main__':main()
