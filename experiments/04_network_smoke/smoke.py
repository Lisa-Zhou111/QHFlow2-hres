"""CPU forward/backward interface smoke test, not physical training."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,json,time,sys
from pathlib import Path
import numpy as np
import torch
from pyscf import gto
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel

p=argparse.ArgumentParser()
p.add_argument('--output',required=True)
a=p.parse_args()
out=Path(a.output)
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
torch.manual_seed(2026)
start=time.perf_counter()
reference=np.load('/scratch/wz2999/experiments/hres_aspirin_scf/18620530/reference.npz',allow_pickle=False)
z=reference['atomic_numbers'].astype(int)
r=reference['coordinates_angstrom']
mol=gto.M(atom=list(zip(z.tolist(),r)),unit='Angstrom',basis='6-31g*',cart=False,verbose=0)
layout=AOLayout.from_pyscf(mol)
model=TemporalResidualModel(layout,hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double()
model.eval()
r_ref=torch.tensor(r,dtype=torch.float64,requires_grad=True)
r_cur=torch.tensor(r,dtype=torch.float64)
r_cur[13,0]+=0.001 # synthetic geometry perturbation only, not an MD step
r_cur.requires_grad_(True)
h=torch.tensor(reference['hamiltonian_hartree'],dtype=torch.float64,requires_grad=True)
print('MODEL_CREATED',sum(p.numel() for p in model.parameters()),flush=True)
delta=model(r_ref,r_cur,h)
checks={'shape_198':tuple(delta.shape)==(198,198),'finite_output':bool(torch.isfinite(delta).all()),'symmetric':bool(torch.allclose(delta,delta.T,atol=1e-12,rtol=0))}
loss=delta.square().mean()
loss.backward()
checks['finite_parameter_gradients']=all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
checks['nonzero_parameter_gradients']=any(bool((p.grad.abs()>0).any()) for p in model.parameters() if p.grad is not None)
input_grads={}
for name,x in [('R_ref',r_ref),('R_current',r_cur),('H_ref',h)]:
    input_grads[name]=None if x.grad is None else float(x.grad.abs().max())
    checks[name+'_connected']=x.grad is not None and bool(torch.isfinite(x.grad).all()) and bool(x.grad.abs().max()>0)
checks['last_atom_H_not_cropped']=h.grad is not None and bool(h.grad[-2:,-2:].abs().max()>0)
# Finite-difference probes on reference inputs ensure the increment, not just
# external H_ref + delta, is conditioned on both reference geometry and H.
base=delta.detach()
with torch.no_grad():
    changed_r=r_ref.detach().clone()
    changed_r[14,1]+=0.002
    dr=float((model(changed_r,r_cur.detach(),h.detach())-base).abs().max())
    changed_h=h.detach().clone()
    changed_h[-1,-2]+=0.001
    changed_h[-2,-1]+=0.001
    dh=float((model(r_ref.detach(),r_cur.detach(),changed_h)-base).abs().max())
    shifted=model(r_ref.detach()+2.,r_cur.detach()+2.,h.detach())
    translate_error=float((shifted-base).abs().max())
checks['reference_geometry_changes_delta']=dr>1e-14
checks['reference_matrix_changes_delta']=dh>1e-14
checks['translation_invariance']=translate_error<1e-8
np.savez_compressed(out/'diagnostic_prediction.npz',delta_hartree=base.numpy(),r_ref_angstrom=r,r_current_angstrom=r_cur.detach().numpy())
model.zero_output_head()
with torch.no_grad():
    initial=model(r_ref.detach(),r_cur.detach(),h.detach())
checks['zero_initial_residual']=bool(torch.equal(initial,torch.zeros_like(initial)))
checks['initial_guess_copies_reference']=bool(torch.equal(h.detach()+initial,h.detach()))
report={'scope':'Synthetic displacement interface test, no SCF target, no optimizer step, no MD trajectory, no precision or speed claim','dtype':'float64','device':'cpu','seed':2026,'hidden_size':8,'bottleneck':4,'gnn_layers':1,'pair_layers':1,'parameter_count':sum(p.numel() for p in model.parameters()),'torch_version':torch.__version__,'output_shape':list(delta.shape),'diagnostic_max_abs_delta_hartree':float(base.abs().max()),'input_gradient_maxima':input_grads,'reference_R_effect':dr,'reference_H_effect':dh,'translation_error':translate_error,'elapsed_seconds':time.perf_counter()-start,'checks':checks,'not_yet_tested':['rotational covariance','training on SCF labels','multi-step MD','speedup']}
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
assert all(checks.values()),'Network smoke checks failed'
print('NETWORK_SMOKE_PASSED',flush=True)
