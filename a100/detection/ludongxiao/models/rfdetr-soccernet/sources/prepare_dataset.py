"""Verify and extract the exact official archive already evaluated on S5000."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

root = Path(__file__).resolve().parent
archive = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'downloads/soccernet_test.zip'
target = root / 'data/soccernet_test'
provenance = json.loads((target / 'provenance.json').read_text())
h = hashlib.sha256()
with archive.open('rb') as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(block)
assert archive.stat().st_size == provenance['archive_bytes']
assert h.hexdigest() == provenance['archive_sha256'], 'Official test archive SHA256 mismatch'
with zipfile.ZipFile(archive) as source:
    for item in source.infolist():
        dest = (target / item.filename).resolve()
        assert dest.is_relative_to(target.resolve()), item.filename
    source.extractall(target)  # zipfile verifies the CRC while reading every member.
print('Dataset archive SHA256/CRC passed; extracted to', target)
