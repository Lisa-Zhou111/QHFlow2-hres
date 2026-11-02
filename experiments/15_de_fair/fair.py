import os,sys,json,ast,textwrap,time
from pathlib import Path
from types import SimpleNamespace
import torch,wandb
repo=Path('/home/wz2999/projects/QHFlow2-hres')
root=Path('/scratch/wz2999/experiments/ablation/fair_1001_1300')
sys.path.insert(0,str(repo/'experiments/13_ablation'))
torch.set_num_interop_threads(1)
source=(Path(__file__).parent/'source_run.py').read_text()
source='\n'.join(l for l in source.splitlines() if not l.startswith('p=argparse.ArgumentParser'))
source=source.replace('torch.set_num_interop_threads(1);','')
start=source.index('run=None');loop=source.index('for step in range(last+1,a.end+1):')
source=source[:start]+'run=None\n'+source[loop:]
tree=ast.parse(source);idx=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.For) and ast.unparse(n.target)=='step')
setup=compile(ast.Module(body=tree.body[:idx],type_ignores=[]),str(__file__),'exec')
body=tree.body[idx].body
# Remove per-arm W&B call; log both results only after completing each pair.
body=[n for n in body if not (isinstance(n,ast.Try) and 'wb.log' in ast.unparse(n))]
one=compile(ast.Module(body=body,type_ignores=[]),str(__file__),'exec')
end=int(sys.argv[1]) if len(sys.argv)>1 else 1300
ns={};runs={}
for arm in 'DE':
 a=SimpleNamespace(arm=arm,phase='fair1001',output=str(root/arm),baseline='/scratch/wz2999/experiments/hres_md10ps_h200/baseline',end=end)
 g={'__file__':str(repo/'experiments/13_ablation/run.py'),'a':a}
 exec(setup,g);assert 1000<=g['last']<=1300;ns[arm]=g
 g['saved_rng']=torch.get_rng_state().clone()
 runs[arm]=wandb.init(entity='jl16678-new-york-university',project='ablation',id='hres-v1-fair1001-'+arm,name='fair1001-'+arm,group='same-node-fair1001',reinit='create_new',resume='allow',dir=str(root/arm),config={'frames_start':1001,'frames_end':1300,'protocol':'serial same process same CPU affinity; alternate order each frame; D five online updates; initialization excluded from accounted','cpu_affinity':sorted(os.sched_getaffinity(0))})
 runs[arm].define_metric('frame');runs[arm].define_metric('*',step_metric='frame')
 for i in range(max(1001,runs[arm].step),g['last']+1):
  row=json.loads((root/arm/f'result_{i:05d}.json').read_text());runs[arm].log({'frame':i,**{k:v for k,v in row.items() if isinstance(v,(int,float,bool))}},step=i)
for step in range(min(g['last'] for g in ns.values())+1,end+1):
 order='DE' if step%2 else 'ED'
 for arm in order:
  g=ns[arm]
  if step<=g['last']:continue
  torch.set_rng_state(g['saved_rng']);g['step']=step;exec(one,g);g['saved_rng']=torch.get_rng_state().clone()
  row=g['row'];row.update(pair_order=order,cpu_affinity=sorted(os.sched_getaffinity(0)))
  g['atomic_json'](root/arm/f'result_{step:05d}.json',row)
 for arm in order:
  row=json.loads((root/arm/f'result_{step:05d}.json').read_text())
  if step>=runs[arm].step:runs[arm].log({'frame':step,**{k:v for k,v in row.items() if isinstance(v,(int,float,bool))}},step=step)
 print('PAIR_COMPLETE',step,order,flush=True)
for run in runs.values():run.finish()
print('FAIR_COMPLETE',flush=True)
