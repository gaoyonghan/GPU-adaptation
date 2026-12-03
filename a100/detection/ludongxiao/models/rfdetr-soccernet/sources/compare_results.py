"""Check the comparison protocol and display S5000/A100 measured results."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
output = Path(sys.argv[1]) if len(sys.argv)>1 else Path((root/'results/latest_a100.txt').read_text().strip())
s5000 = json.loads((root/'baseline_s5000/metrics.json').read_text())
a100 = json.loads((output/'metrics.json').read_text())
for key in ('model_sha256','revision','dataset_revision','annotation_sha256','actual_images',
            'full_split','dtype','batch_size','tf32','input_size','warmup_excluded','preprocessing',
            'postprocessing','timing_formula','timing_excludes','prediction_count'):
    assert a100[key] == s5000[key], (key,a100[key],s5000[key])
assert a100['device'].startswith('cuda:') and 'A100' in a100['device_name']
for name in ('AP','AP50','AP75'):
    assert math.isfinite(a100['accuracy'][name]) and 0 <= a100['accuracy'][name] <= 1
assert (output/'input_manifest.json').read_bytes() == (root/'baseline_s5000/input_manifest.json').read_bytes()
with (output/'forward_timings.csv').open() as stream: rows = list(csv.DictReader(stream))
assert len(rows) == 36750 and len({int(x['image_id']) for x in rows}) == 36750
times = [float(x['forward_seconds']) for x in rows]
assert all(math.isfinite(x) and x > 0 for x in times)
assert math.isclose(math.fsum(times), a100['forward_seconds_total'], rel_tol=1e-10)
assert math.isclose(math.fsum(times)/36750*1000,a100['forward_ms_mean'],rel_tol=1e-10)
lines = ['device,AP_percent,AP50_percent,forward_ms_per_image']
for name,record in [('S5000',s5000),('A100',a100)]:
    lines.append(f"{name},{record['accuracy']['AP']*100:.6f},{record['accuracy']['AP50']*100:.6f},{record['forward_ms_mean']:.6f}")
lines.append(f"S5000_forward_time/A100_forward_time={s5000['forward_ms_mean']/a100['forward_ms_mean']:.6f}")
report = '\n'.join(lines)+'\n'
(output/'comparison.txt').write_text(report)
(output/'comparison_verification.json').write_text(json.dumps({'passed':True,'images':36750,
    'same_input_bytes':True,'same_protocol':True,'forward_csv_verified':True},indent=2)+'\n')
print(report)
