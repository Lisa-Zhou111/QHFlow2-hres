import os,json,time,math,fcntl
from pathlib import Path
import numpy as np
import wandb
root=Path('/scratch/wz2999/experiments/hres_md10ps_h200')
out=root/'wandb_sync';out.mkdir(exist_ok=True)
lock=open(out/'writer.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
names=['online','frozen','previous_density','previous_hamiltonian']
diag=Path('/scratch/wz2999/experiments/hres_diagnostics/records')
sources=[('main-'+m,root/'arms'/str(a),'result_*.json',a) for a,m in enumerate(names)]
sources += [('diagnostic-'+p.name,p,'*.json',None) for p in sorted(diag.iterdir()) if p.is_dir()]
sources += [('baseline-md',root/'baseline','frame_*.npz',None)]
bounds=json.loads((root/'cpu_transition.json').read_text())['resume_steps']
deadline=time.monotonic()+23*3600
while time.monotonic()<deadline:
 status={}
 for name,folder,pattern,arm in sources:
  run=None
  try:
   run=wandb.init(entity='jl16678-new-york-university',project='hres-md10ps',id='md10ps-v1-'+name,name=name,group='main' if name.startswith('main-') else 'diagnostic' if name.startswith('diagnostic-') else 'trajectory',resume='allow',dir=str(out),config={'dt_fs':1,'target_frames':10000,'xc':'B3LYP','basis':'6-31g*','scope':'teacher-forced replay; concurrent timing; diagnostic reruns not timing-paired','source':str(folder)},settings=wandb.Settings(init_timeout=60))
   run.define_metric('frame');run.define_metric('*',step_metric='frame')
   nextstep=run.step;count=0;last=nextstep-1
   for step in range(max(0 if name=='baseline-md' else 1,nextstep),10001):
    f=folder/(('frame_%03d.npz'%step) if name=='baseline-md' else ('result_%05d.json'%step) if arm is not None else ('%05d.json'%step))
    if not f.exists():break
    if f.suffix=='.npz':
     with np.load(f,allow_pickle=False) as x:row=json.loads(str(x['row_json'].item()))
    else:row=json.loads(f.read_text())
    vals={'frame':step}
    for k,v in row.items():
     if isinstance(v,(int,float,bool)) and math.isfinite(v):vals[k]=v
    if arm is not None:
     phase='cpu' if step>bounds[str(arm)] else 'gpu'
     vals['cpu_phase']=int(phase=='cpu')
     for k,v in list(vals.items()):
      if 'seconds' in k:vals[phase+'/'+k]=v
    elif name.startswith('diagnostic-'):vals['diagnostic_rerun']=1
    if row.get('training_losses'):
     vals['training_loss_first']=row['training_losses'][0];vals['training_loss_last']=row['training_losses'][-1]
    run.log(vals,step=step);last=step;count+=1
   run.summary['last_synced_frame']=last
   run.finish();run=None
   status[name]={'last_frame':last,'new_rows':count}
  except Exception as exc:
   status[name]={'error':str(exc)[:800]}
   if run is not None:
    try:run.finish(exit_code=1)
    except Exception:pass
  (out/'status.json').write_text(json.dumps(status,indent=2))
  print(name,status[name],flush=True)
 if all(status.get(name,{}).get('last_frame',-1)>=10000 for name,_,_,_ in sources):break
 time.sleep(300)
