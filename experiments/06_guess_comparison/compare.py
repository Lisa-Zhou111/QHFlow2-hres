"""Frozen-model four-way SCF comparison on one unseen synthetic geometry."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from pyscf import gto,dft,lib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args()
out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
lib.num_threads(4); torch.set_num_threads(4); torch.manual_seed(2026)
source=Path('/scratch/wz2999/experiments/hres_rotation_training/18665352')
pair=np.load(source/'pair.npz'); z=pair['atomic_numbers']; rprev=pair['r_current_angstrom']; hprev=pair['h_current_hartree']; dprev=pair['density_current']
r=rprev.copy(); r[13,0]+=.001
assert not np.array_equal(r,pair['r_previous_angstrom']) and not np.array_equal(r,rprev)
mol=gto.M(atom=list(zip(z.tolist(),r)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=0)
s=mol.intor('int1e_ovlp'); se,sv=np.linalg.eigh(s); shalf=(sv*np.sqrt(se))@sv.T
checkpoint=source/'best.pt'; checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
start=time.perf_counter(); model=TemporalResidualModel(AOLayout.from_pyscf(mol),hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model_state_dict']); model_setup=time.perf_counter()-start
inputs=[torch.tensor(x,dtype=torch.float64) for x in [rprev,r,hprev]]
def predict():
    with torch.no_grad(): return model(*inputs).detach().numpy()
predict() # warmup; not included in steady-state prediction timing
ptimes=[]
for _ in range(3):
    start=time.perf_counter(); predicted=predict(); ptimes.append(time.perf_counter()-start)
hguess=hprev+predicted
np.savez_compressed(out/'frozen_prediction.npz',atomic_numbers=z,r_previous_angstrom=rprev,r_current_angstrom=r,h_previous_hartree=hprev,predicted_residual_hartree=predicted,h_guess_hartree=hguess)
# Prediction above is saved before any current-geometry SCF target is computed.
def solver(name,tight=False):
    m=mol.copy(); m.verbose=4; m.output=str(out/(name+'.log')); m.build(False,False)
    mf=dft.RKS(m); mf.xc='b3lyp'; mf.grids.level=3; mf.max_memory=6000; mf.max_cycle=100
    mf.conv_tol=1e-12 if tight else 1e-10; mf.conv_tol_grad=1e-9 if tight else 1e-7
    mf.chkfile=str(out/(name+'.chk')); return mf
print('FROZEN_PREDICTION_READY',flush=True)
reference=solver('reference',True); reference.kernel(); assert reference.converged
eref=float(reference.e_tot); dref=reference.make_rdm1(); href=reference.get_fock(dm=dref); fref=-reference.nuc_grad_method().kernel()
np.savez_compressed(out/'reference.npz',energy=eref,density=dref,hamiltonian=href,forces=fref,overlap=s)
print('REFERENCE_READY',eref,flush=True)
def density_error(d):
    return float(np.linalg.norm(shalf@(d-dref)@shalf,'fro')/mol.nelectron)
methods=['default','previous_density','previous_hamiltonian','network_residual']; results={k:[] for k in methods}; rng=np.random.default_rng(2026)
for repeat in range(3):
    order=rng.permutation(methods).tolist()
    for method in order:
        mf=solver(f'{method}_{repeat}'); hist=[]
        mf.callback=lambda env:hist.append(float(env['e_tot']))
        start=time.perf_counter()
        if method=='default': dm0=mf.get_init_guess(key=mf.init_guess)
        elif method=='previous_density': dm0=dprev.copy()
        else:
            eh,ch=mf.eig(hprev if method=='previous_hamiltonian' else hguess,s)
            dm0=mf.make_rdm1(ch,mf.get_occ(eh,ch))
        init_seconds=time.perf_counter()-start
        initial_error=density_error(dm0); initial_nelec=float(np.trace(dm0@s))
        start=time.perf_counter(); e=mf.kernel(dm0=dm0); scf_seconds=time.perf_counter()-start
        if not mf.converged: raise RuntimeError(f'{method} did not converge')
        d=mf.make_rdm1(); h=mf.get_fock(dm=d); comm=float(np.max(np.abs(h@d@s-s@d@h)))
        record=dict(repeat=repeat,order=order,cycles=len(hist),scf_seconds=scf_seconds,initialization_seconds=init_seconds,prediction_seconds=float(np.median(ptimes)) if method=='network_residual' else 0.,initial_density_error=initial_error,initial_electron_count=initial_nelec,energy_hartree=float(e),energy_error_hartree=abs(float(e)-eref),final_density_error=density_error(d),final_hamiltonian_rmse_hartree=float(np.sqrt(np.mean((h-href)**2))),commutator_max=comm,converged=bool(mf.converged))
        if repeat==0:
            start=time.perf_counter(); forces=-mf.nuc_grad_method().kernel(); record['force_seconds']=time.perf_counter()-start
            record['max_force_error_hartree_per_bohr']=float(np.max(np.abs(forces-fref)))
        results[method].append(record)
        (out/'partial.json').write_text(json.dumps(results,indent=2)+'\n')
        print('RUN',method,repeat,len(hist),round(scf_seconds,3),record['energy_error_hartree'],flush=True)
rows=[]
for method,runs in results.items():
    initial_h= hprev if method=='previous_hamiltonian' else hguess if method=='network_residual' else None
    row=dict(method=method,cycles=[v['cycles'] for v in runs],scf_seconds_median=float(np.median([v['scf_seconds'] for v in runs])),scf_seconds_range=[min(v['scf_seconds'] for v in runs),max(v['scf_seconds'] for v in runs)],initial_density_error=runs[0]['initial_density_error'],initial_electron_count=runs[0]['initial_electron_count'],initial_hamiltonian_rmse_hartree=None if initial_h is None else float(np.sqrt(np.mean((initial_h-href)**2))),initialization_seconds_median=float(np.median([v['initialization_seconds'] for v in runs])),prediction_seconds_median=runs[0]['prediction_seconds'],energy_error_max_hartree=max(v['energy_error_hartree'] for v in runs),final_density_error_max=max(v['final_density_error'] for v in runs),final_hamiltonian_rmse_max_hartree=max(v['final_hamiltonian_rmse_hartree'] for v in runs),max_force_error_hartree_per_bohr=runs[0]['max_force_error_hartree_per_bohr'])
    row['guess_plus_scf_seconds_median']=float(np.median([v['initialization_seconds']+v['prediction_seconds']+v['scf_seconds'] for v in runs]))
    row['consistent_with_reference']=bool(row['energy_error_max_hartree']<1e-8 and row['final_density_error_max']<1e-7 and row['max_force_error_hartree_per_bohr']<1e-6 and max(v['commutator_max'] for v in runs)<1e-6)
    rows.append(row)
report=dict(scope='One unseen synthetic extrapolation geometry, frozen one-pair-trained model, three sequential randomized timing repeats; not MD or overall online-training speedup',method='RKS/B3LYP',basis='6-31G*',grid_level=3,conv_tol=1e-10,conv_tol_grad=1e-7,reference_conv_tol=1e-12,reference_conv_tol_grad=1e-9,reference_energy_hartree=eref,reference_definition='Tighter default-initialized SCF, cross-checked against four guesses; no global ground-state proof',density_metric='Frobenius norm of S^(1/2)(D-D_ref)S^(1/2) divided by electron count',checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_hash,model_setup_seconds=model_setup,prediction_seconds=ptimes,rows=rows,runs=results,all_consistent=all(row['consistent_with_reference'] for row in rows),timing_exclusions='Common overlap, model startup/warmup, forces, historical training, I/O and job startup excluded from guess_plus_scf timing')
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==checkpoint_hash
(out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(rows,indent=2),flush=True)
assert report['all_consistent'],'Final solutions differ beyond specified tolerances'
print('COMPARISON_PASSED',flush=True)
