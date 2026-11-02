"""One new SCF label and supervised overfit diagnostic; NOT a speed benchmark."""
import argparse,json,os,sys,time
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
ref=np.load('/scratch/wz2999/experiments/hres_aspirin_scf/18620530/reference.npz')
z=ref['atomic_numbers']; r0=ref['coordinates_angstrom']; h0=ref['hamiltonian_hartree']
r1=r0.copy(); r1[13,0]+=.001 # synthetic test pair; no MD timestep implied
mol=gto.M(atom=list(zip(z.tolist(),r1)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=4,output=str(out/'pyscf.log'))
mf=dft.RKS(mol); mf.xc='b3lyp'; mf.grids.level=3; mf.conv_tol=1e-10; mf.conv_tol_grad=1e-7; mf.max_cycle=100; mf.max_memory=6000
mf.chkfile=str(out/'current.chk'); cycles=[]
mf.callback=lambda env: cycles.append(float(env['e_tot']))
s1=mf.get_ovlp()
# Diagonalize the previous H in CURRENT overlap; then occupy 47 orbitals.
e,c=mf.eig(h0,s1); occ=mf.get_occ(e,c); dm0=mf.make_rdm1(c,occ)
assert abs(np.trace(dm0@s1)-mol.nelectron)<1e-8
start=time.perf_counter(); energy=mf.kernel(dm0=dm0)
assert mf.converged,'SCF target did not converge'
d1=mf.make_rdm1(); h1=mf.get_fock(dm=d1); scf_time=time.perf_counter()-start
comm=float(np.max(np.abs(h1@d1@s1-s1@d1@h1)))
assert comm<1e-6 and np.isfinite(h1).all(),'Invalid SCF label'
target=h1-h0
np.savez_compressed(out/'pair.npz',atomic_numbers=z,r_previous_angstrom=r0,r_current_angstrom=r1,h_previous_hartree=h0,h_current_hartree=h1,target_residual_hartree=target,overlap_current=s1,density_current=d1,energy_current_hartree=energy)
print('SCF_LABEL_READY',len(cycles),scf_time,flush=True)
layout=AOLayout.from_pyscf(mol)
model=TemporalResidualModel(layout,hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=True).double()
inputs=[torch.tensor(x,dtype=torch.float64) for x in [r0,r1,h0]]
y=torch.tensor(target,dtype=torch.float64); scale=float(y.square().mean().sqrt())
assert scale>1e-12
opt=torch.optim.Adam(model.parameters(),lr=1e-3)
model.eval() # this architecture has no need for stochastic training layers here
losses=[]; best=float('inf'); best_step=0; best_prediction=None; parameter_gradients_finite=True
start=time.perf_counter()
for step in range(41):
    pred=model(*inputs); loss=((pred-y)/scale).square().mean()
    value=float(loss.detach()); losses.append(value)
    assert np.isfinite(value)
    if value<best:
        best=value; best_step=step; best_prediction=pred.detach().numpy().copy()
        torch.save({'model_state_dict':model.state_dict(),'step':step,'normalized_mse':value,'model_config':dict(hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1),'basis':'6-31g*','xc':'b3lyp','atomic_numbers':z.tolist()},out/'best.pt')
    if step%10==0: print('TRAIN',step,value,flush=True)
    if step==40: break
    opt.zero_grad(set_to_none=True); loss.backward()
    parameter_gradients_finite &= all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    assert parameter_gradients_finite
    torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
    opt.step()
np.savez_compressed(out/'best_prediction.npz',predicted_residual_hartree=best_prediction,target_residual_hartree=target)
report=dict(scope='Single synthetic geometry pair, real SCF label, training-set fit only; no MD, held-out accuracy or SCF speedup claim',method='RKS/B3LYP',basis='6-31G*',grid_level=3,conv_tol=1e-10,conv_tol_grad=1e-7,scf_converged=bool(mf.converged),scf_cycles_logged=len(cycles),scf_seconds=scf_time,commutator_max=comm,target_rms_hartree=scale,initial_rmse_hartree=scale*losses[0]**.5,best_rmse_hartree=scale*best**.5,best_step=best_step,normalized_mse_history=losses,training_seconds=time.perf_counter()-start,checks=dict(finite_parameter_gradients=parameter_gradients_finite,zero_initial_prediction=abs(losses[0]-1)<1e-12,training_error_reduced=best<.8*losses[0]))
(out/'training.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2),flush=True)
assert all(report['checks'].values())
print('PAIR_TRAINING_PASSED',flush=True)
