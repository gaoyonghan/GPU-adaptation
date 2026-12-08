"""Verify native weights and fetch pinned pure-Python runtime packages locally."""
from pathlib import Path,PurePosixPath
import fcntl
import hashlib
import json
import subprocess
import zipfile
from download_assets import fetch_asset

MODEL=Path(__file__).resolve().parents[1]
CONFIG=json.loads((MODEL/'inference/model_config.json').read_text())


if __name__=='__main__':
    weights=MODEL/'weights';weights.mkdir(exist_ok=True)
    lock=(weights/'.download.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hashes={}
    for name,meta in CONFIG['weight_artifacts'].items():
        url='https://hf-mirror.com/{}/resolve/{}/{}?download=true'.format(CONFIG['model_id'],CONFIG['revision'],name)
        fetch_asset(url,weights/name,meta)
        hashes[name]=hashlib.sha256((weights/name).read_bytes()).hexdigest()
    cache=MODEL/'inference/vendor_wheels';cache.mkdir(exist_ok=True)
    wanted={'ultralytics-8.3.0-py3-none-any.whl':'3137c4921c18c8ddf610f64f1badc2dad2a9fd182e10218c2bbb29caee308b9e',
        'ultralytics_thop-2.0.18-py3-none-any.whl':'2bb44851ad224b116c3995b02dd5e474a5ccf00acf237fe0edb9e1506ede04ec'}
    if not all((cache/f).is_file() for f in wanted):
        import sys
        subprocess.run([sys.executable,'-m','pip','download','--no-deps','--dest',str(cache),
            '--index-url','https://pypi.tuna.tsinghua.edu.cn/simple','ultralytics==8.3.0','ultralytics-thop==2.0.18'],check=True)
    vendor=MODEL/'inference/vendor';vendor.mkdir(exist_ok=True)
    manifest={}
    for file,expected in wanted.items():
        path=cache/file
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Vendor wheel hash mismatch')
        with zipfile.ZipFile(path) as z:
            for entry in z.infolist():
                parts=PurePosixPath(entry.filename).parts
                if '..' in parts or entry.filename.startswith('/') or '\\' in entry.filename:raise ValueError('Unsafe wheel path')
                if entry.is_dir():continue
                raw=z.read(entry);dest=vendor.joinpath(*parts);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
                manifest[entry.filename]=hashlib.sha256(raw).hexdigest()
    (MODEL/'inference/vendor_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (weights/'source.json').write_text(json.dumps(dict(repo_id=CONFIG['model_id'],revision=CONFIG['revision'],
        artifact_sha256=hashes,vendor_wheel_sha256=wanted),indent=2)+'\n')
    print('Native YOLO checkpoint and isolated pinned vendor source ready',flush=True)
