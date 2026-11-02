"""One H200 allocation: 5 independent 3-thread workers, streaming atomic frames."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from hres_io import atomic_json
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--end',type=int,required=True);a=p.parse_args()
root=Path(a.root);code=Path(__file__).resolve().parent
valid=json.loads((root/'gpu_validation.json').read_text());assert valid['passed']
segment=root/'segments'/f'{a.end:05d}';segment.mkdir(parents=True,exist_ok=True)
commands=[('baseline',[sys.executable,str(code/'baseline.py'),'--output',str(root/'baseline'),'--dt','1','--steps',str(a.end)])]
commands += [(f'arm{i}',[sys.executable,str(code/'run.py'),'--output',str(root/'arms'/str(i)),'--arm',str(i),'--baseline',str(root/'baseline'),'--end',str(a.end)]) for i in range(4)]
processes=[];streams=[];start=time.time();ok=False
try:
 for name,cmd in commands:
  log=(segment/f'{name}.log').open('a',buffering=1);streams.append(log)
  processes.append((name,subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)))
 while True:
  statuses={name:proc.poll() for name,proc in processes}
  if any(v is not None and v!=0 for v in statuses.values()):raise RuntimeError(str(statuses))
  if all(v==0 for v in statuses.values()):break
  time.sleep(5)
 atomic_json(segment/'completed.json',dict(end=a.end,job_id=os.environ.get('SLURM_JOB_ID'),wall_seconds=time.time()-start,statuses=statuses))
 subprocess.run([sys.executable,str(code/'summarize.py'),'--root',str(root),'--end',str(a.end)],check=True)
 ok=True
finally:
 for name,proc in processes:
  if proc.poll() is None:proc.terminate()
 for name,proc in processes:
  try:proc.wait(timeout=20)
  except subprocess.TimeoutExpired:proc.kill();proc.wait()
 for stream in streams:stream.close()
 if not ok:atomic_json(segment/'failure.json',dict(end=a.end,job_id=os.environ.get('SLURM_JOB_ID'),wall_seconds=time.time()-start,statuses={n:p.returncode for n,p in processes}))
print('SEGMENT_COMPLETE',a.end,flush=True)
