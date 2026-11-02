"""Read-only audit of archived online checkpoints; never trains the production model."""
import sys,json,os,time
from pathlib import Path
import numpy as np
import torch
from pyscf import lib
from core import ROOT,prepare,guess,diagnostics,cheap_metrics,density_from_h,atomic_json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
lib.num_threads(4);torch.set_num_threads(4);torch.set_num_interop_threads(1)
out=Path('/scratch/wz2999/experiments/hres_diagnostics');reports=[]
for step in [1000]:
    ctx=prepare(step);nxt=prepare(step+1)
    path=ROOT/'arms/0'/f'checkpoint_{step:05d}.pt';state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['trained_through_frame']==step
    model=TemporalResidualModel(AOLayout.from_pyscf(ctx['mol']),hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
    model.load_state_dict(state['model_state_dict']);torch.set_rng_state(state['torch_rng_state'].cpu())
    opt=torch.optim.Adam(model.parameters(),lr=1e-3);opt.load_state_dict(state['optimizer_state_dict'])
    def predict(c):
        inp=[torch.tensor(x,dtype=torch.float64) for x in [c['prev']['coordinates_angstrom'],c['f']['coordinates_angstrom'],c['prev']['hamiltonian_hartree']]]
        with torch.no_grad():delta=model(*inp).numpy()
        h=c['prev']['hamiltonian_hartree']+delta;dm,_,_=density_from_h(h,c['s'],c['nocc'])
        return inp,delta,h,dm
    saved_dm,saved_h,_=guess(ctx,'online')
    inp,delta,h,dm=predict(ctx)
    report=dict(step=step,trained_through=step,loss_before_updates_recorded=state['record']['training_losses'],pre_training_same_frame=diagnostics(ctx,saved_dm,saved_h),post_training_same_frame=diagnostics(ctx,dm,h))
    _,next_delta,next_h,next_dm=predict(nxt)
    with np.load(ROOT/'arms/0'/f'prediction_{step+1:03d}.npz') as f:stored=f['residual']
    report['next_prediction_reproduction_max_abs_hartree']=float(np.max(np.abs(next_delta-stored)))
    report['next_prediction_reproduced']=report['next_prediction_reproduction_max_abs_hartree']<1e-7
    report['post_training_next_frame']=diagnostics(nxt,next_dm,next_h)
    target=torch.tensor(ctx['f']['hamiltonian_hartree']-ctx['prev']['hamiltonian_hartree'],dtype=torch.float64)
    scale=max(float(target.square().mean().sqrt()),1e-8);opt.zero_grad(set_to_none=True)
    loss=((model(*inp)-target)/scale).square().mean();loss.backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    report.update(eval_mode_gradients_present=bool(grads),all_gradients_finite=all(bool(torch.isfinite(g).all()) for g in grads),gradient_norm=float(torch.sqrt(sum(g.square().sum() for g in grads))),target_rms_hartree=scale,learning_rates=[g['lr'] for g in opt.param_groups],dropout_modules=[dict(name=n,p=m.p,training=m.training) for n,m in model.named_modules() if isinstance(m,torch.nn.Dropout)],batchnorm_modules=[n for n,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)],loss_targets='H-residual only; no explicit density or SCF residual objective',audit_label='Saved tighter baseline H used only for this offline gradient check; production trains on its own converged H')
    assert report['eval_mode_gradients_present'] and report['all_gradients_finite']
    reports.append(report)
atomic_json(out/'training_audit.json',dict(reports=reports,scope='Checkpoint post-update outputs vs saved pre-update predictions; same-frame fit is not held-out accuracy; immutable production checkpoint, no optimizer step performed'))
print(json.dumps(reports),flush=True)
