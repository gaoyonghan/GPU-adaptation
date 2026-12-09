import hashlib,json,os,subprocess,sys
from pathlib import Path

def verify_artifacts(weights):
    weights=Path(weights)
    manifest=json.loads((weights/'artifact_manifest.json').read_text())
    required={'model.onnx','vision_from_onnx.safetensors','imagenet_text_features.safetensors','zeroshot_protocol.json','config.json','preprocessor_config.json','text_encoder/model.safetensors'}
    if not required.issubset(manifest):raise ValueError('Incomplete artifact manifest')
    for name,entry in manifest.items():
        path=weights/name
        if not path.resolve().is_relative_to(weights.resolve()):raise ValueError('Invalid manifest path')
        h=hashlib.sha256()
        with path.open('rb') as f:
            while b:=f.read(4*1024*1024):h.update(b)
        if path.stat().st_size!=entry['size'] or h.hexdigest()!=entry['sha256']:
            raise ValueError('Artifact hash mismatch: '+name)
    return manifest

def ensure_artifacts(weights):
    weights=Path(weights)
    if not (weights/'artifact_manifest.json').is_file():
        subprocess.run([sys.executable,str(Path(__file__).with_name('prepare_artifacts.py'))],env={**os.environ,'MUSA_VISIBLE_DEVICES':''},check=True)
    return verify_artifacts(weights)
