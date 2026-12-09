"""Execute this fixed Core ML MIL graph using PyTorch; no alternate checkpoint."""
import sys,types,struct
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from types import SimpleNamespace

class Processor:
    def __call__(self,images,return_tensors='pt'):
        # RGB pixels 0..255; normalization is already embedded in MIL.
        from torchvision.transforms.functional import resize,center_crop,pil_to_tensor
        from torchvision.transforms import InterpolationMode
        image=center_crop(resize(images,256,InterpolationMode.BICUBIC),[256,256])
        return {'pixel_values':pil_to_tensor(image).float().unsqueeze(0)}

class MILModel(torch.nn.Module):
    def __init__(self,weights,dtype=torch.float16):
        super().__init__();self.dtype=dtype
        root=Path(__file__).parent/'runtime';sys.path.insert(0,str(root))
        pkg=types.ModuleType('coremltools');pkg.__path__=[str(root/'coremltools')];sys.modules['coremltools']=pkg
        from coremltools.proto import Model_pb2,MIL_pb2
        spec=Model_pb2.Model();spec.ParseFromString((weights/'FastViTT8F16.mlpackage/Data/com.apple.CoreML/model.mlmodel').read_bytes())
        self.ops=list(next(iter(spec.mlProgram.functions['main'].block_specializations.values())).operations)
        self.raw=(weights/'FastViTT8F16.mlpackage/Data/com.apple.CoreML/weights/weight.bin').read_bytes()
        self.constants={};self.tensor_names={}
        for op in self.ops:
            if op.type=='const':
                name=op.outputs[0].name;v=op.attributes['val'];typ=v.type.tensorType;dt=MIL_pb2.DataType.Name(typ.dataType)
                shape=tuple(d.constant.size for d in typ.dimensions)
                if v.HasField('blobFileValue'):
                    off=v.blobFileValue.offset;magic,kind,size,offset=struct.unpack_from('<IIQQ',self.raw,off)
                    if magic!=0xdeadbeef or dt!='FLOAT16':raise ValueError('Unsupported blob')
                    arr=np.frombuffer(self.raw,dtype='<f2',count=size//2,offset=offset).copy().reshape(shape)
                else:
                    t=v.immediateValue.tensor
                    if dt=='STRING':arr=list(t.strings.values)
                    elif dt=='FLOAT16':arr=np.frombuffer(t.bytes.values,dtype='<f2').copy().reshape(shape)
                    elif dt=='FLOAT32':arr=np.array(t.floats.values,dtype='float32').reshape(shape)
                    elif dt=='INT32':arr=np.array(t.ints.values).reshape(shape)
                    elif dt=='BOOL':arr=np.array(t.bools.values).reshape(shape)
                    else:raise ValueError(dt)
                if dt.startswith('FLOAT'):
                    key='c'+str(len(self.tensor_names));self.register_buffer(key,torch.as_tensor(arr).to(dtype));self.tensor_names[name]=key
                else:
                    self.constants[name]=arr.item() if isinstance(arr,np.ndarray) and not shape else arr.tolist() if isinstance(arr,np.ndarray) else arr[0] if len(arr)==1 else arr
        classify=next(o for o in self.ops if o.type=='classify')
        labels=[x.immediateValue.tensor.strings.values[0] for x in classify.inputs['classes'].arguments[0].value.immediateValue.list.values]
        assert len(labels)==1000
        self.config=SimpleNamespace(num_labels=1000,id2label=dict(enumerate(labels)))
        supported={'const','cast','conv','gelu','add','mul','sub','avg_pool','relu','sigmoid','reduce_mean','reshape','linear','softmax','classify'}
        assert all(o.type in supported for o in self.ops)
    def forward(self,pixel_values):
        env=dict(self.constants);env.update({n:getattr(self,k) for n,k in self.tensor_names.items()});env['image']=pixel_values
        for o in self.ops:
            t=o.type
            if t=='const':continue
            if t=='classify':return SimpleNamespace(logits=env[o.inputs['probabilities'].arguments[0].name])
            a={k:env[v.arguments[0].name] for k,v in o.inputs.items()};x=a.get('x')
            if t=='cast': y=x.float() if a['dtype']=='fp32' else x.to(self.dtype)
            elif t in ('add','mul','sub'):y={'add':torch.add,'mul':torch.mul,'sub':torch.sub}[t](x,a['y'])
            elif t=='conv':
                assert a['pad_type']=='custom'
                h0,h1,w0,w1=a['pad'];y=F.conv2d(F.pad(x,(w0,w1,h0,h1)),a['weight'],a.get('bias'),tuple(a['strides']),0,tuple(a['dilations']),a['groups'])
            elif t=='gelu':y=F.gelu(x,approximate='tanh' if a['mode']=='TANH_APPROXIMATION' else 'none')
            elif t=='relu':y=F.relu(x)
            elif t=='sigmoid':y=torch.sigmoid(x)
            elif t=='avg_pool':
                assert a['pad_type']=='custom' and not any(a['pad'])
                y=F.avg_pool2d(x,tuple(a['kernel_sizes']),tuple(a['strides']),ceil_mode=a['ceil_mode'],count_include_pad=not a['exclude_padding_from_average'])
            elif t=='reduce_mean':y=x.mean(tuple(a['axes']),keepdim=a['keep_dims'])
            elif t=='reshape':
                assert len(a['shape'])==2 and a['shape'][0]==1; y=x.reshape(x.shape[0],-1)
            elif t=='linear':y=F.linear(x,a['weight'],a.get('bias'))
            elif t=='softmax':y=F.softmax(x,dim=a['axis'])
            else:raise RuntimeError(t)
            env[o.outputs[0].name]=y
        raise RuntimeError('Missing classifier')
