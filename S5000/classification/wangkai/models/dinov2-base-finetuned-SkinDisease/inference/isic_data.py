from pathlib import Path
from collections import Counter
import zipfile,csv,io,json,hashlib,os
from PIL import Image
from torch.utils.data import Dataset

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class ISICTest(Dataset):
    def __init__(self,input_dir,processor,limit=None):
        self.data_dir=Path(input_dir).expanduser().resolve(strict=True);self.image_dir=self.data_dir;self.processor=processor
        self.image_zip=self.data_dir/'ISIC2018_Task3_Test_Input.zip';gt=self.data_dir/'ISIC2018_Task3_Test_GroundTruth.zip'
        self.paths=[self.image_zip,gt];self.sources=[]
        for f in self.paths:
            before=f.stat();h=file_hash(f);after=f.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Source changed while hashing')
            self.sources.append({'file':f.name,'bytes':after.st_size,'mtime_ns':after.st_mtime_ns,'sha256':h})
        self.mapping={'MEL':12,'NV':26,'BCC':0,'DF':25,'VASC':30}
        self.target_names={'MEL':'Melanoma','NV':'nevus','BCC':'Basal Cell Carcinoma','DF':'dermatofibroma','VASC':'vascular lesion'}
        config=json.loads((Path(__file__).resolve().parents[1]/'weights/config.json').read_text())
        if any(config['id2label'][str(i)]!=self.target_names[c] for c,i in self.mapping.items()):raise ValueError('Checkpoint class mapping differs')
        with zipfile.ZipFile(gt) as z:
            csvs=[n for n in z.namelist() if n.endswith('ISIC2018_Task3_Test_GroundTruth.csv')]
            if len(csvs)!=1:raise ValueError('Expected one ground-truth CSV')
            rows=list(csv.DictReader(io.StringIO(z.read(csvs[0]).decode('utf-8-sig'))))
        self.members={}
        with zipfile.ZipFile(self.image_zip) as z:
            for n in z.namelist():
                if n.lower().endswith('.jpg'):
                    sid=Path(n).stem
                    if sid in self.members:raise ValueError('Duplicate image ID in ZIP')
                    self.members[sid]=n
        self.source_counts=Counter();self.mapped_counts=Counter();seen=set();eligible=[]
        expected_cols={'MEL','NV','BCC','AKIEC','BKL','DF','VASC'}
        for row in rows:
            sid=row['image']
            if sid in seen or sid not in self.members:raise ValueError('Duplicate or missing image ID')
            seen.add(sid)
            if set(row)-{'image'}!=expected_cols:raise ValueError('Unexpected annotation columns')
            values={k:float(row[k]) for k in expected_cols}
            if any(v not in (0.,1.) for v in values.values()) or sum(values.values())!=1:raise ValueError('Non one-hot ground truth')
            code=next(k for k,v in values.items() if v==1);self.source_counts[code]+=1
            if code in self.mapping:eligible.append((sid,self.mapping[code]))
        if seen!=set(self.members):raise ValueError('Image/annotation IDs differ')
        self.available_rows=len(rows);self.total_rows=len(eligible)
        expected={'NV':909,'BKL':217,'MEL':171,'AKIEC':43,'BCC':93,'VASC':35,'DF':44}
        if self.available_rows!=1512 or self.total_rows!=1252 or dict(self.source_counts)!=expected:raise ValueError('Unexpected ISIC2018 test composition')
        self.excluded_counts={k:self.source_counts[k] for k in ['AKIEC','BKL']}
        self.samples=eligible[:limit];self.mapped_counts.update(t for _,t in self.samples)
        if not self.samples:raise ValueError('Empty selected scope')
        self._zip=None;self._pid=None
    def __getstate__(self):
        state=dict(self.__dict__);state['_zip']=None;state['_pid']=None;return state
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        if self._zip is None or self._pid!=os.getpid():
            self._zip=zipfile.ZipFile(self.image_zip);self._pid=os.getpid()
        sid,target=self.samples[i]
        with Image.open(io.BytesIO(self._zip.read(self.members[sid]))) as image:
            pixels=self.processor(images=image.convert('RGB'),return_tensors='pt')['pixel_values'][0]
        return pixels,target,sid
    def verify_sources_unchanged(self):
        for path,source in zip(self.paths,self.sources):
            s=path.stat()
            if (s.st_size,s.st_mtime_ns)!=(source['bytes'],source['mtime_ns']):raise RuntimeError('Source ZIP changed during inference')
