import csv,hashlib
from pathlib import Path
from collections import Counter
from PIL import Image
from torch.utils.data import Dataset

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

class IndoorTest(Dataset):
    def __init__(self,input_dir,processor,limit=None):
        self.data_dir=Path(input_dir).expanduser().resolve(strict=True)
        self.image_dir=self.data_dir
        self.processor=processor
        self.mapping={'Bathroom':0,'Bedroom':1,'Dinning':2,'Kitchen':3,'Livingroom':5}
        manifest=Path(__file__).parent/'house_rooms_manifest.csv'
        self.samples=[];self.hashes={};seen=set();self.source_counts=Counter();self.mapped_counts=Counter()
        with manifest.open(encoding='utf-8',newline='') as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            name=row['file_name'];target=int(row['class_id']);path=(self.image_dir/name).resolve(strict=True)
            if not path.is_relative_to(self.image_dir) or name in seen:raise ValueError('Invalid or duplicate path')
            if self.mapping.get(Path(name).parts[0])!=target:raise ValueError('Invalid label mapping')
            seen.add(name);self.source_counts[Path(name).parts[0]]+=1
            if limit is None or len(self.samples)<limit:
                self.samples.append((name,target));self.hashes[name]=row['image_sha256'];self.mapped_counts[target]+=1
        self.total_rows=len(rows)
        if not self.samples:raise ValueError('Empty dataset')
        self.manifest_hash=file_hash(manifest)
        self.sources=[{'manifest':str(manifest),'sha256':self.manifest_hash,'rows':len(rows),'selected_rows':len(self.samples)}]
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        name,target=self.samples[i];path=self.image_dir/name
        if file_hash(path)!=self.hashes[name]:raise RuntimeError(f'Image changed: {name}')
        with Image.open(path) as im:
            pixels=self.processor(images=im.convert('RGB'),return_tensors='pt')['pixel_values'][0]
        return pixels,target,name
    def verify_sources_unchanged(self):
        if file_hash(Path(__file__).parent/'house_rooms_manifest.csv')!=self.manifest_hash:raise RuntimeError('Manifest changed')
