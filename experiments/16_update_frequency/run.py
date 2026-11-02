"""Chronological test-then-train replay; four independent comparison arms."""
import argparse,hashlib,json,os,socket,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"11_md10ps_cpu"))
from hres_io import atomic_json,wait_file
from density_loss import density_loss
import wb
from pyscf import gto,dft,lib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--arm',choices=list('ABCDE'),required=True); p.add_argument('--phase',choices=['pilot','full'],required=True); p.add_argument('--baseline',required=True); p.add_argument('--end',type=int,required=True); p.add_argument('--update-frequency',type=int,required=True); p.add_argument('--update-steps',type=int,required=True); a=p.parse_args(); assert a.arm=='D' and (a.update_frequency,a.update_steps) in [(1,2),(1,1),(2,1),(5,1)]
method='online' if a.arm!='E' else 'previous_hamiltonian'
linear=a.arm in ['B','D','E']; dloss=a.arm in ['C','D']
out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
lib.num_threads(3); torch.set_num_threads(3); torch.set_num_interop_threads(1); torch.manual_seed(2026)
base=Path(a.baseline); ckpt=Path('/scratch/wz2999/experiments/hres_rotation_training/18665352/best.pt'); sha=hashlib.sha256(ckpt.read_bytes()).hexdigest()
initial=np.load(wait_file(base/'frame_000.npz')); z=initial['atomic_numbers']
def molecule(r):return gto.M(atom=list(zip(z.tolist(),r)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=0)
model=None; opt=None
if method in ['online','frozen']:
 model=TemporalResidualModel(AOLayout.from_pyscf(molecule(initial['coordinates_angstrom'])),hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
 model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model_state_dict'])
 model=model.cpu()
 if method=='online':opt=torch.optim.Adam(model.parameters(),lr=1e-3)
config=dict(method=method,hostname=socket.gethostname(),baseline=str(base),initial_checkpoint=str(ckpt),checkpoint_sha256=sha,frames=10000,dt_fs=1.0,device='cpu',gpu_name=None,updates_per_frame=a.update_steps/a.update_frequency,learning_rate=1e-3 if method=='online' else None,loss='mean squared residual error normalized by current label RMS; training only',gradient_clip_norm=10.,replay_buffer=False,training_scope='current frame only; no future labels',torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),pyscf_threads=lib.num_threads(),conv_tol=1e-10,conv_tol_grad=1e-7,scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
config.update(arm=a.arm,phase=a.phase,baseline_kind='linear_H' if linear else 'previous_H',objective='D-MSE-orthogonal-normalized' if dloss else 'H-MSE-residual-normalized',frames=a.end,nn_inputs='previous R,current R,previous converged H for all A-D',initial_checkpoint_note='same original synthetic-pair checkpoint in all four arms',density_loss_scale='constant projector RMS squared 4*nocc/nao^2',pilot_and_full='separate fresh runs from same checkpoint')
config.update(update_frequency=a.update_frequency,update_steps=a.update_steps,schedule='train after evaluation when frame modulo frequency equals zero',experiment='D update frequency ablation; fresh original checkpoint; frames 1-300')
config['objective']=config['objective'] if method=='online' else 'none'
config['loss']=('orthogonal density MSE divided by constant 4*nocc/nao**2' if dloss else 'residual H MSE divided by current target residual RMS squared') if method=='online' else 'none'
# Per-frame atomic commit: online checkpoint owns model/Adam/RNG and its result.
checkpoint=out/'latest.pt'
if method=='online' and checkpoint.exists():
 state=torch.load(checkpoint,map_location='cpu',weights_only=True)
 model.load_state_dict(state['model_state_dict']);opt.load_state_dict(state['optimizer_state_dict'])
 torch.set_rng_state(state['torch_rng_state'].cpu())
 last=state['trained_through_frame'];atomic_json(out/f'result_{last:05d}.json',state['record'])
else:
 files=list(out.glob('result_*.json'));last=max([int(f.stem.split('_')[1]) for f in files],default=0)
 if method=='online':assert last==0, 'Missing model checkpoint for existing online results'
assert last<=a.end<=10000
config['initialization_note']='Fresh identical CPU initialization per phase; subsequent resumes restore CPU model, Adam and RNG'
config['process_job_id']=os.environ.get('SLURM_JOB_ID');config['restart_after_frame']=last
atomic_json(out/'config.json',config)
if model is not None:
 assert all(p.device.type=='cpu' for p in model.parameters())
 if opt is not None:
  assert all(v.device.type=='cpu' for st in opt.state.values() for v in st.values() if isinstance(v,torch.Tensor))
 print('CPU_MODEL_AND_OPTIMIZER_VERIFIED',method,last,flush=True)
print('ARM_RESUME',a.arm,last,flush=True)
run=None
try:run=wb.start(out,a.arm,a.phase,config)
except Exception as exc:
 atomic_json(out/'wandb_error.json',dict(error=str(exc)[:1000]));print('WANDB_UNAVAILABLE: local records remain authoritative',flush=True)
if run is not None:
 for past in range(1,last+1):
  if past>=run.step:wb.log(run,json.loads((out/f'result_{past:05d}.json').read_text()))
for step in range(last+1,a.end+1):
 wait_file(base/f'frame_{step:03d}.npz')
 frame_started=time.perf_counter()
 prev=np.load(base/f'frame_{step-1:03d}.npz'); current=np.load(base/f'frame_{step:03d}.npz')
 # Before prediction, access only the current geometry; all electronic inputs are past-frame data.
 rp=prev['coordinates_angstrom']; r=current['coordinates_angstrom']; hp=prev['hamiltonian_hartree']; dp=prev['density']; mol=molecule(r); s=mol.intor('int1e_ovlp')
 hbase=hp.copy()
 if linear and step>=2:
  with np.load(base/f'frame_{step-2:03d}.npz') as older:
   assert np.array_equal(older['atomic_numbers'],z);hbase=2*hp-older['hamiltonian_hartree']
 assert np.array_equal(current['atomic_numbers'],z) and hbase.shape==s.shape
 inputs=[torch.tensor(x,dtype=torch.float64,device='cpu') for x in [rp,r,hp]]
 prediction_time=prediction_cpu=0.; delta=None
 if model is not None:
  if step==last+1:
   rng_cpu=torch.get_rng_state()
   with torch.no_grad(): model(*inputs)
   torch.set_rng_state(rng_cpu)
  wall=time.perf_counter(); cpu=time.process_time()
  with torch.no_grad(): delta=model(*inputs).detach().cpu().numpy()
  prediction_time=time.perf_counter()-wall; prediction_cpu=time.process_time()-cpu
  assert np.isfinite(delta).all()
  np.savez_compressed(out/f'prediction_{step:03d}.npz',residual=delta,trained_through_frame=((step-1)//a.update_frequency)*a.update_frequency,baseline_h=hbase)
 m=mol.copy();m.verbose=0
 mf=dft.RKS(m); mf.xc='b3lyp'; mf.grids.level=3; mf.max_memory=6000; mf.max_cycle=100; mf.conv_tol=1e-10; mf.conv_tol_grad=1e-7; mf.chkfile=None
 start=time.perf_counter()
 if method=='previous_density':dm=dp.copy(); hg=None
 else:
  hg=hbase+(delta if delta is not None else 0.); e,c=mf.eig(hg,s); dm=mf.make_rdm1(c,mf.get_occ(e,c))
 init_time=time.perf_counter()-start; hist=[]; mf.callback=lambda env:hist.append(float(env['e_tot']))
 wall=time.perf_counter(); energy=mf.kernel(dm0=dm); scf_time=time.perf_counter()-wall
 row=dict(step=step,method=a.arm,phase=a.phase,linear_fallback=bool(linear and step==1),converged=bool(mf.converged),cycles=len(hist),prediction_seconds=prediction_time,prediction_cpu_seconds=prediction_cpu,initialization_seconds=init_time,scf_seconds=scf_time,training_seconds=0.,force_seconds=0.)
 if not mf.converged:
  row['consistent']=False;atomic_json(out/'failure.json',row);raise RuntimeError('SCF failed; do not train on invalid labels')
 d=mf.make_rdm1(); h=mf.get_fock(dm=d); comm=float(np.max(np.abs(h@d@s-s@d@h)))
 wall=time.perf_counter(); forces=-mf.nuc_grad_method().kernel();row['force_seconds']=time.perf_counter()-wall
 # Reference labels become available only AFTER the prediction and SCF run.
 hr=current['hamiltonian_hartree']; dr=current['density']; er=float(current['energy_hartree']); fr=current['forces_hartree_per_bohr']
 se,sv=np.linalg.eigh(s); sh=(sv*np.sqrt(se))@sv.T
 row.update(initial_h_rmse_hartree=float(np.sqrt(np.mean((hg-hr)**2))) if hg is not None else None,initial_density_error=float(np.linalg.norm(sh@(dm-dr)@sh,'fro')/mol.nelectron),energy_error_hartree=abs(float(energy)-er),max_force_error_hartree_per_bohr=float(np.max(np.abs(forces-fr))),final_density_error=float(np.linalg.norm(sh@(d-dr)@sh,'fro')/mol.nelectron),commutator_max=comm)
 row['consistent']=bool(row['energy_error_hartree']<1e-8 and row['max_force_error_hartree_per_bohr']<1e-6 and row['final_density_error']<1e-7 and comm<1e-6)
 if not row['consistent']:
  atomic_json(out/'failure.json',row);raise RuntimeError('Electronic solution differs; stop before training')
 # Diagnostics use current reference only after SCF, never as network inputs.
 diagnostic_start=time.perf_counter()
 eref,cref=mf.eig(hr,s);ng=mol.nelectron//2
 eg,cg=mf.eig(hg,s);overlap=cref[:,:ng].T@s@cg[:,:ng];sing=np.linalg.svd(overlap,compute_uv=False)
 row['virtual_electron_leakage']=float(2*np.sum(1-np.clip(sing**2,0,1)))
 row['occupied_subspace_mismatch_count']=int(np.sum(sing**2<.5))
 row['predicted_gap_hartree']=float(eg[ng]-eg[ng-1]);row['reference_gap_hartree']=float(eref[ng]-eref[ng-1])
 mo=cref.T@hg@cref;oo=np.linalg.eigvalsh(mo[:ng,:ng]);vv=np.linalg.eigvalsh(mo[ng:,ng:]);order=np.argsort(np.r_[oo,vv])[:ng]
 row['block_diagonal_wrong_occupied_count']=int(np.sum(order>=ng))
 row['diagnostic_seconds']=time.perf_counter()-diagnostic_start
 row.update(update_frequency=a.update_frequency,update_steps=a.update_steps,training_performed=bool(step%a.update_frequency==0),gradient_updates_this_frame=a.update_steps if step%a.update_frequency==0 else 0,cumulative_gradient_updates=(step//a.update_frequency)*a.update_steps,last_training_frame=(step//a.update_frequency)*a.update_frequency)
 if method=='online' and step%a.update_frequency==0:
  wall=time.perf_counter();target=torch.tensor(h-hbase,dtype=torch.float64);scale=max(float(target.square().mean().sqrt()),1e-8)
  st=torch.tensor((sv/np.sqrt(se))@sv.T,dtype=torch.float64);ht=torch.tensor(hbase,dtype=torch.float64);pt=torch.tensor(sh@d@sh,dtype=torch.float64)
  def objective(pred):
   return density_loss(ht+pred,st,pt,ng) if dloss else ((pred-target)/scale).square().mean()
  losses=[];grad_norms=[]
  for update in range(a.update_steps):
   opt.zero_grad(set_to_none=True);pred=model(*inputs);loss=objective(pred);losses.append(float(loss.detach()));assert np.isfinite(losses[-1]);loss.backward()
   grads=[p.grad for p in model.parameters() if p.grad is not None];assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
   norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),10.));assert np.isfinite(norm);grad_norms.append(norm);opt.step()
  with torch.no_grad():post_loss=float(objective(model(*inputs)))
  row.update(training_seconds=time.perf_counter()-wall,training_losses=losses,loss_before=losses[0],loss_after=post_loss,loss_ratio=post_loss/max(losses[0],1e-30),gradient_norm_max=max(grad_norms),gradient_norm_mean=float(np.mean(grad_norms)),gradient_clip_fraction=float(np.mean(np.array(grad_norms)>10)),gradients_finite=True)
 row['guess_plus_scf_seconds']=prediction_time+init_time+scf_time
 row['accounted_step_seconds']=row['guess_plus_scf_seconds']+row['force_seconds']+row['training_seconds']
 row['total_with_diagnostics_seconds']=row['accounted_step_seconds']+row['diagnostic_seconds']
 row['hostname']=socket.gethostname();row['job_id']=os.environ.get('SLURM_JOB_ID')
 row['frame_compute_seconds']=time.perf_counter()-frame_started
 row['scf_energy_history']=hist
 if method=='online':
  tmp=out/'latest.tmp'
  torch.save(dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),trained_through_frame=step,torch_rng_state=torch.get_rng_state(),record=row,config=config),tmp)
  tmp.replace(checkpoint)
  if step%1000==0 or step==a.end:
   import shutil
   shutil.copy2(checkpoint,out/f'checkpoint_{step:05d}.pt')
 atomic_json(out/f'result_{step:05d}.json',row)
 atomic_json(out/'progress.json',row)
 try:wb.log(run,row)
 except Exception as exc:print('WANDB_LOG_ERROR',type(exc).__name__,flush=True)
 print('STEP',step,method,'cycles',len(hist),'H_RMSE',row['initial_h_rmse_hartree'],'train_s',row['training_seconds'],flush=True)
assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==sha
print('ARM_SEGMENT_COMPLETE',method,a.end,flush=True)

if run is not None:run.finish()
