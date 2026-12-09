#!/usr/bin/env python3
import argparse,json,subprocess,sys,datetime,os
from pathlib import Path
WK=Path(__file__).resolve().parent; ROOT=WK.parents[1]
p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('gpu',type=int);p.add_argument('phase',choices=['smoke','full']);a=p.parse_args()
profiles=json.loads((WK/'environment/unified-run-profiles.json').read_text())
if a.model not in profiles:p.error('Unknown model')
v=profiles[a.model]
if not v['state'].startswith('process_pass'):p.error('Blocked model: '+a.model+'; see README known limitations')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=WK/'models'/a.model/'result'/('unified_'+a.phase+'_'+stamp);out.mkdir(parents=True)
old=Path('/mnt/data/model inference for GPU adaptation'); aliases=['/workspace',str(old),'/home/ecs-user/model inference for GPU adaptation']
cmd=v['command'][:];cmd[cmd.index('--name')+1]='wk-'+stamp.lower()
for i,x in enumerate(cmd):
 if x.startswith('MTHREADS_VISIBLE_DEVICES='):cmd[i]='MTHREADS_VISIBLE_DEVICES='+str(a.gpu)
 if x.startswith('PYTHONPATH='):cmd[i]='PYTHONPATH=/workspace/classification/wk/environment/unified-extra'
 if x.startswith('type=bind,src='):
  dst=x.split(',dst=',1)[1]
  src=ROOT if dst in aliases else out
  cmd[i]=f'type=bind,src={src},dst={dst}'
if a.phase=='full':
 idx=cmd.index('--limit');del cmd[idx:idx+2]
cmd[cmd.index('zhangqiao-classification-s5000-unified:1.0')]=os.getenv('S5000_IMAGE','zhangqiao-classification-s5000-unified:1.0')
# Use actual caller IDs and device groups, as in the reference launcher.
cmd[cmd.index('--user')+1]=f'{os.getuid()}:{os.getgid()}'
if subprocess.run(['docker','info'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:cmd=cmd[2:]
(out/'launcher.json').write_text(json.dumps({'command':cmd,'phase':a.phase,'physical_gpu':a.gpu},indent=2))
print('Results:',out,flush=True)
with (out/'launcher.log').open('w') as log:
 proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
 code=proc.wait()
(out/'launcher_status.json').write_text(json.dumps({'exit_code':code,'state':'completed' if code==0 else 'failed'}))
raise SystemExit(code)
