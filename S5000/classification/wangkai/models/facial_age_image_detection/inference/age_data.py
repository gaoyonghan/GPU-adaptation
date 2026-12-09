from pathlib import Path
from collections import Counter
import hashlib,json
import pyarrow as pa
import pyarrow.ipc as ipc
from PIL import Image
import io
from torch.utils.data import Dataset
LABELS=['01','02','03','04','05','06-07','08-09','10-12','13-15','16-20','21-25','26-30','31-35','36-40','41-45','46-50','51-55','56-60','61-65','66-70','71-80','81-90','90+']
UPPER=[1,2,3,4,5,7,9,12,15,20,25,30,35,40,45,50,55,60,65,70,80,90]
def age_to_id(age):
    if not isinstance(age,int) or age<1:raise ValueError(f'Invalid age {age}')
    for i,upper in enumerate(UPPER):
        if age<=upper:return i
    return 22

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class AgeTest(Dataset):
    def __init__(self,input_dir,processor,limit=None):
        self.data_dir=Path(input_dir).expanduser().resolve(strict=True);self.image_dir=self.data_dir;self.processor=processor
        self.path=self.data_dir/'data-00000-of-00001.arrow';before=self.path.stat();digest=file_hash(self.path);self._table=None
        table=self.table();self.ages=table['age'].to_pylist();self.total_rows=len(self.ages)
        if self.total_rows!=23704:raise ValueError('Expected 23704 UTKFace source rows')
        cfg=json.loads((Path(__file__).resolve().parents[1]/'weights/config.json').read_text())
        if [cfg['id2label'][str(i)] for i in range(23)]!=LABELS:raise ValueError('Model labels differ from age mapping')
        provenance=json.loads(Path(__file__).with_name('age_mapping_provenance.json').read_text())
        for age,label in provenance['author_label_dict'].items():
            if LABELS[age_to_id(int(age))]!=label:raise ValueError('Mapping disagrees with author notebook')
        all_samples=[(f'utkface:{i:06d}',age_to_id(age)) for i,age in enumerate(self.ages)]
        self.samples=all_samples[:limit]
        if not self.samples:raise ValueError('Empty selection')
        self.source_counts=Counter(self.ages);self.mapped_counts=Counter(t for _,t in self.samples)
        self.mapping={str(age):age_to_id(age) for age in sorted(self.source_counts)}
        after=self.path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Arrow changed during preparation')
        self.sources=[{'file':self.path.name,'bytes':after.st_size,'mtime_ns':after.st_mtime_ns,'sha256':digest,'rows':self.total_rows,'selected_rows':len(self.samples),'split':'train as stored locally; not an independent holdout claim'}]
        self._table=None
    def table(self):
        if self._table is None:
            with pa.memory_map(str(self.path),'r') as f:self._table=ipc.open_stream(f).read_all().select(['image','age'])
        return self._table
    def __getstate__(self):
        state=dict(self.__dict__);state['_table']=None;return state
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        sid,target=self.samples[i];idx=int(sid.rsplit(':',1)[1]);content=self.table()['image'][idx].as_py()['bytes']
        if not content:raise ValueError('No embedded image bytes')
        with Image.open(io.BytesIO(content)) as im:x=self.processor(images=im.convert('RGB'),return_tensors='pt')['pixel_values'][0]
        return x,target,sid
    def verify_sources_unchanged(self):
        s=self.path.stat();source=self.sources[0]
        if (s.st_size,s.st_mtime_ns)!=(source['bytes'],source['mtime_ns']):raise RuntimeError('Arrow changed during inference')
