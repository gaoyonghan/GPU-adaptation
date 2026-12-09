
import difflib
import pathlib
import re

OWNER=pathlib.Path(__file__).resolve().parents[1]

def replace_device(text):
    text,count=re.subn(r'^([ \t]*)import torch\s*\n',r'\1import torch\n\1import torch_musa\n',text,count=1,flags=re.M)
    text=text.replace('torch.cuda.is_available()', 'torch.musa.is_available()')
    text=text.replace('.cuda()', '.to("musa:0")')
    text=text.replace("'cuda:0'", "'musa:0'").replace('"cuda:0"', '"musa:0"')
    text=text.replace('CUDA_VISIBLE_DEVICES', 'MUSA_VISIBLE_DEVICES').replace('CUDA不可用','MUSA不可用')
    if 'torch.musa.is_available()' in text and 'return torch.device("cpu")' in text:
        raise ValueError('Remove CPU fallback')
    return text

def replace_timing(text):
    text=text.replace('device.type in {"cuda", "npu"}','device.type in {"cuda", "npu", "musa"}')
    text=text.replace('api = torch.cuda if device.type == "cuda" else torch.npu if device.type == "npu" else None','api = getattr(torch, device.type) if device.type in {"cuda", "npu", "musa"} else None')
    text=text.replace('api = torch.cuda if device.type == "cuda" else torch.npu','api = getattr(torch, device.type)')
    return replace_math(text)

def replace_math(text):
    return text.replace('    elif device.type == "npu":\n        math =', '''    elif device.type == "musa":
        math = {"matmul_reduced_precision": bool(torch.musa.matmul.allow_tf32),
                "conv_reduced_precision": bool(torch.backends.mudnn.allow_tf32)}
    elif device.type == "npu":
        math =''',1)

def replace_info(text):
    text=replace_math(text)
    split='    elif device.type == "npu":\n        environment'
    if split in text:
        text=text.replace(split,'''    elif device.type == "musa":
        props = torch.musa.get_device_properties(device)
        environment["musa"] = {"name": props.name, "total_memory_bytes": props.total_memory,
                               "runtime": getattr(torch.version, "musa", None)}
    elif device.type == "npu":
        environment''',1)
    return text

def port(model):
    changes=[]
    for path in (model/'inference.py',model/'inference'/'model.py',*sorted((model/'inference').rglob('evaluate_model.py')),*sorted((model/'inference').rglob('print_model_info.py'))):
        if not path.is_file():
            continue
        original=path.read_text()
        if path.name=='evaluate_model.py':
            updated=replace_timing(original)
        elif path.name=='print_model_info.py':
            updated=replace_info(original)
        else:
            updated=replace_device(original) if ('torch.cuda.is_available()' in original or '.cuda()' in original) else original.replace('CUDA_VISIBLE_DEVICES','MUSA_VISIBLE_DEVICES')
        if updated!=original:
            compile(updated,str(path),'exec')
            name=path.relative_to(model).as_posix()
            changes.extend(difflib.unified_diff(original.splitlines(keepends=True),updated.splitlines(keepends=True),f'a/{name}',f'b/{name}'))
            path.write_text(updated)
    if not changes:
        raise RuntimeError(f'No MUSA changes for {model.name}')
    (model/'s5000-musa.patch').write_text(''.join(changes))
