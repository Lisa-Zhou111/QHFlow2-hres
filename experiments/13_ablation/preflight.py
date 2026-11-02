import json,sys,os
from pathlib import Path
import torch,numpy as np
from density_loss import OccupiedProjector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'12_baselines_diagnostics'))
from core import prepare,lib,atomic_json
lib.num_threads(3);torch.set_num_threads(3)
root=Path('/scratch/wz2999/experiments/ablation');torch.manual_seed(2026)
x=(torch.diag(torch.tensor([-3.,-2.,-.5,.3,.6,1.],dtype=torch.float64))+.01*torch.randn(6,6,dtype=torch.float64)).requires_grad_()
assert torch.autograd.gradcheck(lambda z:OccupiedProjector.apply(z,3),(x,),eps=1e-6,atol=1e-5,rtol=1e-4)
c=prepare(2);h=torch.tensor(c['f']['hamiltonian_hartree'],dtype=torch.float64);si=torch.tensor(c['si'],dtype=torch.float64);p=OccupiedProjector.apply(si@h@si,c['nocc']).detach().numpy()
err=float(np.linalg.norm(p-c['sh']@c['f']['density']@c['sh'])/94);assert err<1e-7
r=dict(gradient_check=True,reference_density_error=err,wandb=False)
try:
 import wandb
 run=wandb.init(entity='jl16678-new-york-university',project='ablation',id='hres-v1-preflight',name='validation-gradient-and-sync',group='validation',dir=str(root),resume='allow',settings=wandb.Settings(init_timeout=60))
 run.log({'validation/gradient_check':1,'validation/reference_density_error':err});r.update(wandb=True,wandb_url=run.url);run.finish()
except Exception as exc:r['wandb_error']=str(exc)[:1000]
atomic_json(root/'preflight.json',r);print(json.dumps(r),flush=True)
