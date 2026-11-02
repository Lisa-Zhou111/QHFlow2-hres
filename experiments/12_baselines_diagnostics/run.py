import argparse,json,os,time,socket
from pathlib import Path
import numpy as np
from pyscf import lib
from core import ROOT,METHODS,prepare,guess,diagnostics,oracle_check,run_scf,atomic_json
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['pilot','baseline','diagnostics'],required=True);p.add_argument('--method',choices=METHODS);p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=1900);p.add_argument('--frames');p.add_argument('--output',default='/scratch/wz2999/experiments/hres_diagnostics');a=p.parse_args()
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS','4')));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
steps=[int(x) for x in a.frames.split(',')] if a.frames else list(range(a.start,a.end+1))
if a.mode=='pilot':steps=[2,500,1500];methods=METHODS
elif a.mode=='baseline':assert a.method in METHODS[4:];methods=[a.method]
else:methods=METHODS[:4]
for step in steps:
    ctx=prepare(step);oracle=oracle_check(ctx)
    atomic_json(out/'ao_checks'/f'{step:05d}.json',dict(step=step,signature=ctx['ao_signature_sha256'],overlap_min=ctx['overlap_min'],overlap_condition=ctx['overlap_condition'],converged_h_to_d=oracle))
    for method in methods:
        path=out/'records'/method/f'{step:05d}.json'
        if path.exists():
            saved=json.loads(path.read_text());assert saved['schema']==1
            if a.mode=='pilot' and method in METHODS[4:]:assert saved['converged'] and saved['consistent']
            continue
        wall=time.perf_counter();dm,h,meta=guess(ctx,method);guess_s=time.perf_counter()-wall
        row=dict(schema=1,step=step,method=method,hostname=socket.gethostname(),job_id=os.environ.get('SLURM_JOB_ID'),initialization_seconds_reconstructed=guess_s,**meta,**diagnostics(ctx,dm,h))
        if method in METHODS[:4]:
            original=json.loads((ROOT/'arms'/str(METHODS.index(method))/f'result_{step:05d}.json').read_text())
            row.update({k:original.get(k) for k in ['converged','cycles','consistent','scf_seconds','force_seconds','prediction_seconds','training_seconds','energy_error_hartree','final_density_error','max_force_error_hartree_per_bohr','commutator_max']})
            row['scf_source']='historical saved run; not re-run';row['force_checked']=True
            row['density_metric_reconstruction_error']=abs(row['initial_density_error']-original['initial_density_error'])
            assert row['density_metric_reconstruction_error']<1e-7,'Reconstructed D differs from original metric'
            if h is not None:assert abs(row['initial_h_rmse_hartree']-original['initial_h_rmse_hartree'])<1e-10
        else:
            row.update(run_scf(ctx,dm,forces=step in [2,1500]));row['scf_source']='new baseline with identical SCF tolerances'
        atomic_json(path,row)
        print('RESULT',step,method,'cycles',row['cycles'],'converged',row['converged'],'consistent',row['consistent'],'D',row['initial_density_error'],'R',row['initial_scf_residual_orthogonal_per_electron'],flush=True)
        if a.mode=='pilot':assert row['converged'] and row['consistent'],row
if a.mode=='pilot':
    # Step 1 has a documented history fallback, excluded from linear extrapolation statistics.
    ctx=prepare(1);dl,hl,meta=guess(ctx,'linear_hamiltonian');dp,hp,_=guess(ctx,'previous_hamiltonian');assert np.array_equal(dl,dp)
    atomic_json(out/'pilot_passed.json',dict(passed=True,frames=steps,step1_fallback=meta,methods=methods))
print('DONE',a.mode,steps[0],steps[-1],flush=True)
