"""Four frozen guesses on the same 12 baseline MD frames; no online updates."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from pyscf import gto,dft,lib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
p=argparse.ArgumentParser(); p.add_argument('--baseline',required=True); p.add_argument('--output',required=True); a=p.parse_args()
base=Path(a.baseline); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
lib.num_threads(4); torch.set_num_threads(4); torch.manual_seed(2026)
config=json.loads((base/'config.json').read_text()); nsteps=config['steps']; ckpt=Path('/scratch/wz2999/experiments/hres_rotation_training/18665352/best.pt'); sha=hashlib.sha256(ckpt.read_bytes()).hexdigest()
first=np.load(base/'frame_000.npz'); z=first['atomic_numbers']
def molecule(r): return gto.M(atom=list(zip(z.tolist(),r)),unit='Angstrom',basis='6-31g*',cart=False,charge=0,spin=0,verbose=0)
model=TemporalResidualModel(AOLayout.from_pyscf(molecule(first['coordinates_angstrom'])),hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model_state_dict'])
train=np.load(ckpt.parent/'pair.npz'); rng=np.random.default_rng(208); methods=['default','previous_density','previous_hamiltonian','network_residual']; records=[]
for step in range(1,nsteps+1):
    prev=np.load(base/f'frame_{step-1:03d}.npz'); cur=np.load(base/f'frame_{step:03d}.npz'); r=cur['coordinates_angstrom']; rp=prev['coordinates_angstrom']; hp=prev['hamiltonian_hartree']; dp=prev['density']
    assert not np.array_equal(r,train['r_previous_angstrom']) and not np.array_equal(r,train['r_current_angstrom'])
    inp=[torch.tensor(x,dtype=torch.float64) for x in [rp,r,hp]]
    if step==1:
        with torch.no_grad(): model(*inp) # warmup
    start=time.perf_counter()
    with torch.no_grad(): delta=model(*inp).detach().numpy()
    pred_time=time.perf_counter()-start; hg=hp+delta
    np.savez_compressed(out/f'prediction_{step:03d}.npz',residual=delta)
    mol=molecule(r); s=mol.intor('int1e_ovlp'); se,sv=np.linalg.eigh(s); sh=(sv*np.sqrt(se))@sv.T
    hr=cur['hamiltonian_hartree']; dr=cur['density']; er=float(cur['energy_hartree']); fr=cur['forces_hartree_per_bohr']
    def derr(d): return float(np.linalg.norm(sh@(d-dr)@sh,'fro')/mol.nelectron)
    order=rng.permutation(methods).tolist()
    for method in order:
        m=mol.copy(); m.verbose=4; m.output=str(out/f'{step:03d}_{method}.log'); m.build(False,False)
        mf=dft.RKS(m); mf.xc='b3lyp'; mf.grids.level=3; mf.conv_tol=1e-10; mf.conv_tol_grad=1e-7; mf.max_cycle=100; mf.max_memory=6000; mf.chkfile=str(out/f'{step:03d}_{method}.chk')
        hist=[]; mf.callback=lambda env:hist.append(float(env['e_tot']))
        start=time.perf_counter()
        if method=='default': dm=mf.get_init_guess(key=mf.init_guess)
        elif method=='previous_density': dm=dp.copy()
        else:
            eig,c=mf.eig(hp if method=='previous_hamiltonian' else hg,s); dm=mf.make_rdm1(c,mf.get_occ(eig,c))
        init_time=time.perf_counter()-start; initial_density_error=derr(dm)
        start=time.perf_counter(); e=mf.kernel(dm0=dm); scf_time=time.perf_counter()-start
        row=dict(step=step,time_fs=step*config['dt_fs'],method=method,order=order,converged=bool(mf.converged),cycles=len(hist),scf_seconds=scf_time,initialization_seconds=init_time,prediction_seconds=pred_time if method=='network_residual' else 0.,initial_density_error=initial_density_error,initial_h_rmse_hartree=float(np.sqrt(np.mean(((hp if method=='previous_hamiltonian' else hg)-hr)**2))) if method in ['previous_hamiltonian','network_residual'] else None)
        if mf.converged:
            d=mf.make_rdm1(); h=mf.get_fock(dm=d); comm=float(np.max(np.abs(h@d@s-s@d@h)))
            start=time.perf_counter(); f=-mf.nuc_grad_method().kernel(); force_time=time.perf_counter()-start
            row.update(energy_error_hartree=abs(float(e)-er),final_density_error=derr(d),max_force_error_hartree_per_bohr=float(np.max(np.abs(f-fr))),commutator_max=comm,force_seconds=force_time)
            row['consistent']=bool(row['energy_error_hartree']<1e-8 and row['final_density_error']<1e-7 and row['max_force_error_hartree_per_bohr']<1e-6 and comm<1e-6)
        else: row['consistent']=False
        row['guess_plus_scf_seconds']=init_time+scf_time+row['prediction_seconds']
        records.append(row); (out/'progress.json').write_text(json.dumps(records,indent=2)+'\n')
        print('COMPARE',step,method,len(hist),round(row['guess_plus_scf_seconds'],3),row['consistent'],flush=True)
summary=[]
for method in methods:
    rr=[x for x in records if x['method']==method]
    summary.append(dict(method=method,frames=len(rr),converged=sum(x['converged'] for x in rr),consistent=sum(x['consistent'] for x in rr),cycles_mean=float(np.mean([x['cycles'] for x in rr])),cycles_total=sum(x['cycles'] for x in rr),cycles=[x['cycles'] for x in rr],guess_plus_scf_seconds_total=sum(x['guess_plus_scf_seconds'] for x in rr),guess_plus_scf_seconds_mean=float(np.mean([x['guess_plus_scf_seconds'] for x in rr])),initial_density_error_mean=float(np.mean([x['initial_density_error'] for x in rr])),initial_h_rmse_mean_hartree=float(np.mean([x['initial_h_rmse_hartree'] for x in rr])) if method in ['previous_hamiltonian','network_residual'] else None,max_energy_error_hartree=max((x.get('energy_error_hartree',float('inf')) for x in rr)),max_force_error_hartree_per_bohr=max((x.get('max_force_error_hartree_per_bohr',float('inf')) for x in rr))))
paired={}
for baseline in ['previous_density','previous_hamiltonian']:
    b=[x for x in records if x['method']==baseline]; nn=[x for x in records if x['method']=='network_residual']
    paired[baseline]=dict(network_fewer_cycles=sum(n['cycles']<x['cycles'] for n,x in zip(nn,b)),equal_cycles=sum(n['cycles']==x['cycles'] for n,x in zip(nn,b)),network_more_cycles=sum(n['cycles']>x['cycles'] for n,x in zip(nn,b)),network_lower_H_error=sum(n['initial_h_rmse_hartree']<x['initial_h_rmse_hartree'] for n,x in zip(nn,b)) if baseline=='previous_hamiltonian' else None)
assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==sha
report=dict(scope='12 correlated, unseen MD geometries from 3 fs baseline; frozen model trained on one synthetic pair, NOT online learning',baseline=str(base),checkpoint=str(ckpt),checkpoint_sha256=sha,config=config,summary=summary,paired=paired,records=records,timing_exclusions='force time, training, model initialization/warmup, common overlap, and diagnostics excluded; not end-to-end MD speedup',all_consistent=all(r['consistent'] for r in records))
(out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(summary,indent=2),flush=True); print('MD_COMPARISON_FINISHED',flush=True)
