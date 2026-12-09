from pathlib import Path
import hashlib,io,json
from collections import Counter
import pyarrow as pa
import pyarrow.ipc as ipc
from PIL import Image
from torch.utils.data import Dataset

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class SceneTest(Dataset):
    def __init__(self,input_dir,processor,names,limit=None):
        self.data_dir=Path(input_dir).expanduser().resolve(strict=True);self.image_dir=self.data_dir
        self.path=self.data_dir/'data-00000-of-00001.arrow';self.processor=processor
        self.before=self.path.stat();self.digest=file_hash(self.path)
        self._table=None;table=self.table()
        features=json.loads(table.schema.metadata[b'huggingface'])['info']['features']
        self.source_names=features['labels']['names']
        reverse={v:k for k,v in names.items()};self.mapping={i:reverse.get(n) for i,n in enumerate(self.source_names)}
        labels=table['labels'].to_pylist();self.total_rows=len(labels)
        self.source_counts=Counter(labels);self.mapped_counts=Counter();all_samples=[]
        for i,lab in enumerate(labels):
            if not isinstance(lab,int) or not 0<=lab<len(self.source_names):raise ValueError('Invalid label')
            target=self.mapping[lab]
            if target is None:raise ValueError(f'Observed unsupported source class {self.source_names[lab]}')
            all_samples.append((f'indoor_scene:{i:06d}',target))
        if self.total_rows!=1558:raise ValueError('Expected 1558 source test images')
        self.samples=all_samples[:limit];self.mapped_counts.update(t for _,t in self.samples)
        if not self.samples:raise ValueError('No selected images')
        self.sources=[{'file':self.path.name,'sha256':self.digest,'rows':self.total_rows,'selected_rows':len(self.samples)}]
        self._table=None
    def table(self):
        if self._table is None:
            with pa.memory_map(str(self.path),'r') as f:self._table=ipc.open_stream(f).read_all()
        return self._table
    def __getstate__(self):
        state=dict(self.__dict__);state['_table']=None;return state
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):
        sid,target=self.samples[index];i=int(sid.rsplit(':',1)[1]);record=self.table()['image'][i].as_py()
        if not record.get('bytes'):raise ValueError(f'Missing embedded image: {sid}')
        with Image.open(io.BytesIO(record['bytes'])) as image:
            pixels=self.processor(images=image.convert('RGB'),return_tensors='pt')['pixel_values'][0]
        return pixels,target,sid
    def verify_sources_unchanged(self):
        now=self.path.stat()
        if (now.st_size,now.st_mtime_ns)!=(self.before.st_size,self.before.st_mtime_ns):raise RuntimeError('Arrow source changed')
