import sys,json,time
from pathlib import Path
import numpy as np
import torch
from pyscf import gto
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
out=Path('/scratch/wz2999/experiments/hres_md10ps_h200')
assert torch.cuda.is_available(), 'CUDA required; no silent CPU fallback'
assert 'H200' in torch.cuda.get_device_name(0)
torch.set_num_threads(4);torch.manual_seed(2026)
x=np.load('/scratch/wz2999/experiments/hres_md_baseline/18683868/0/frame_000.npz')
z=x['atomic_numbers']; r=x['coordinates_angstrom']; h=x['hamiltonian_hartree']
mol=gto.M(atom=list(zip(z.tolist(),r)),basis='6-31g*',verbose=0)
model=TemporalResidualModel(AOLayout.from_pyscf(mol),hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
ck=torch.load('/scratch/wz2999/experiments/hres_rotation_training/18665352/best.pt',map_location='cpu',weights_only=True)
model.load_state_dict(ck['model_state_dict'])
r1=r.copy();r1[13,0]+=.001
inputs=[torch.tensor(v,dtype=torch.float64) for v in [r,r1,h]]
with torch.no_grad(): cpu=model(*inputs)
model=model.cuda(); inputs=[v.cuda() for v in inputs]
with torch.no_grad(): gpu=model(*inputs)
err=float((gpu.cpu()-cpu).abs().max()); assert err<1e-7,err
opt=torch.optim.Adam(model.parameters(),lr=1e-3)
loss=(model(*inputs)/1e-3).square().mean();loss.backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
opt.step();torch.cuda.synchronize()
assert all(p.device.type=='cuda' for p in model.parameters())
torch.save(dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state()),out/'smoke_checkpoint.pt')
state=torch.load(out/'smoke_checkpoint.pt',map_location='cpu',weights_only=True)
model.load_state_dict(state['model_state_dict']);opt.load_state_dict(state['optimizer_state_dict'])
torch.set_rng_state(state['torch_rng_state'].cpu());torch.cuda.set_rng_state(state['cuda_rng_state'].cpu())
opt.zero_grad(set_to_none=True);restart_loss=(model(*inputs)/1e-3).square().mean();restart_loss.backward();opt.step();torch.cuda.synchronize()
with torch.no_grad():assert torch.isfinite(model(*inputs)).all()
report=dict(passed=True,device=torch.cuda.get_device_name(0),torch=torch.__version__,cpu_gpu_max_abs_hartree=err,loss=float(loss),max_memory_bytes=torch.cuda.max_memory_allocated())
(out/'gpu_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
