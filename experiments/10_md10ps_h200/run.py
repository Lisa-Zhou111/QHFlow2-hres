"""Chronological test-then-train replay; four independent comparison arms."""
import argparse,hashlib,json,os,socket,sys,time
from pathlib import Path
import numpy as np
import torch
from hres_io import atomic_json,wait_file
from pyscf import gto,dft,lib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--arm',type=int,required=True); p.add_argument('--baseline',required=True); p.add_argument('--end',type=int,required=True); a=p.parse_args()
method=['online','frozen','previous_density','previous_hamiltonian'][a.arm]
out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
lib.num_threads(3); torch.set_num_threads(3); torch.set_num_interop_threads(1); torch.manual_seed(2026)
base=Path(a.baseline); ckpt=Path('/scratch/wz2999/experiments/hres_rotation_training/18665352/best.pt'); sha=hashlib.sha256(ckpt.read_bytes()).hexdigest()
initial=np.load(wait_file(base/'frame_000.npz')); z=initial['atomic_numbers']
def molecule(r):return gto.M(atom=list(zip(z.tolist(),r)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=0)
model=None; opt=None
if method in ['online','frozen']:
 model=TemporalResidualModel(AOLayout.from_pyscf(molecule(initial['coordinates_angstrom'])),hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
 model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model_state_dict'])
 assert torch.cuda.is_available() and 'H200' in torch.cuda.get_device_name(0)
 model=model.cuda()
 if method=='online':opt=torch.optim.Adam(model.parameters(),lr=1e-3)
config=dict(method=method,hostname=socket.gethostname(),baseline=str(base),initial_checkpoint=str(ckpt),checkpoint_sha256=sha,frames=10000,dt_fs=1.0,device='cuda' if model is not None else 'cpu',gpu_name=torch.cuda.get_device_name(0) if model is not None else None,updates_per_frame=5 if method=='online' else 0,learning_rate=1e-3 if method=='online' else None,loss='mean squared residual error normalized by current label RMS; training only',gradient_clip_norm=10.,replay_buffer=False,training_scope='current frame only; no future labels',torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),pyscf_threads=lib.num_threads(),conv_tol=1e-10,conv_tol_grad=1e-7,scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
# Per-frame atomic commit: online checkpoint owns model/Adam/RNG and its result.
checkpoint=out/'latest.pt'
if method=='online' and checkpoint.exists():
 state=torch.load(checkpoint,map_location='cpu',weights_only=True)
 model.load_state_dict(state['model_state_dict']);opt.load_state_dict(state['optimizer_state_dict'])
 torch.set_rng_state(state['torch_rng_state'].cpu());torch.cuda.set_rng_state(state['cuda_rng_state'].cpu())
 last=state['trained_through_frame'];atomic_json(out/f'result_{last:05d}.json',state['record'])
else:
 files=list(out.glob('result_*.json'));last=max([int(f.stem.split('_')[1]) for f in files],default=0)
 if method=='online':assert last==0, 'Missing model checkpoint for existing online results'
assert last<=a.end<=10000
config['process_job_id']=os.environ.get('SLURM_JOB_ID');config['restart_after_frame']=last
atomic_json(out/'config.json',config)
print('ARM_RESUME',method,last,flush=True)
for step in range(last+1,a.end+1):
 wait_file(base/f'frame_{step:03d}.npz')
 frame_started=time.perf_counter()
 prev=np.load(base/f'frame_{step-1:03d}.npz'); current=np.load(base/f'frame_{step:03d}.npz')
 # Before prediction, access only the current geometry; all electronic inputs are past-frame data.
 rp=prev['coordinates_angstrom']; r=current['coordinates_angstrom']; hp=prev['hamiltonian_hartree']; dp=prev['density']; mol=molecule(r); s=mol.intor('int1e_ovlp')
 inputs=[torch.tensor(x,dtype=torch.float64,device='cuda' if model is not None else 'cpu') for x in [rp,r,hp]]
 prediction_time=prediction_cpu=0.; delta=None
 if model is not None:
  if step==last+1:
   rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state()
   with torch.no_grad(): model(*inputs)
   torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state(rng_cuda)
  torch.cuda.synchronize();wall=time.perf_counter(); cpu=time.process_time()
  with torch.no_grad(): delta=model(*inputs).detach().cpu().numpy()
  prediction_time=time.perf_counter()-wall; prediction_cpu=time.process_time()-cpu
  assert np.isfinite(delta).all()
  np.savez_compressed(out/f'prediction_{step:03d}.npz',residual=delta,trained_through_frame=step-1 if method=='online' else 0)
 m=mol.copy();m.verbose=0
 mf=dft.RKS(m); mf.xc='b3lyp'; mf.grids.level=3; mf.max_memory=6000; mf.max_cycle=100; mf.conv_tol=1e-10; mf.conv_tol_grad=1e-7; mf.chkfile=None
 start=time.perf_counter()
 if method=='previous_density':dm=dp.copy(); hg=None
 else:
  hg=hp+(delta if delta is not None else 0.); e,c=mf.eig(hg,s); dm=mf.make_rdm1(c,mf.get_occ(e,c))
 init_time=time.perf_counter()-start; hist=[]; mf.callback=lambda env:hist.append(float(env['e_tot']))
 wall=time.perf_counter(); energy=mf.kernel(dm0=dm); scf_time=time.perf_counter()-wall
 row=dict(step=step,method=method,converged=bool(mf.converged),cycles=len(hist),prediction_seconds=prediction_time,prediction_cpu_seconds=prediction_cpu,initialization_seconds=init_time,scf_seconds=scf_time,training_seconds=0.,force_seconds=0.)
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
 if method=='online':
  # Train on this arm's just-converged SCF, NOT the tighter future/reference trajectory labels.
  wall=time.perf_counter(); target=torch.tensor(h-hp,dtype=torch.float64,device='cuda'); scale=max(float(target.square().mean().sqrt()),1e-8);losses=[]
  for update in range(5):
   opt.zero_grad(set_to_none=True); pred=model(*inputs); loss=((pred-target)/scale).square().mean(); losses.append(float(loss.detach()));assert np.isfinite(losses[-1]); loss.backward()
   assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
   torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
  torch.cuda.synchronize();row['training_seconds']=time.perf_counter()-wall;row['training_losses']=losses
 row['guess_plus_scf_seconds']=prediction_time+init_time+scf_time
 row['accounted_step_seconds']=row['guess_plus_scf_seconds']+row['force_seconds']+row['training_seconds']
 row['hostname']=socket.gethostname();row['job_id']=os.environ.get('SLURM_JOB_ID')
 row['frame_compute_seconds']=time.perf_counter()-frame_started
 row['scf_energy_history']=hist
 if method=='online':
  tmp=out/'latest.tmp'
  torch.save(dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),trained_through_frame=step,torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),record=row,config=config),tmp)
  tmp.replace(checkpoint)
  if step%1000==0:
   import shutil
   shutil.copy2(checkpoint,out/f'checkpoint_{step:05d}.pt')
 atomic_json(out/f'result_{step:05d}.json',row)
 atomic_json(out/'progress.json',row)
 print('STEP',step,method,'cycles',len(hist),'H_RMSE',row['initial_h_rmse_hartree'],'train_s',row['training_seconds'],flush=True)
assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==sha
print('ARM_SEGMENT_COMPLETE',method,a.end,flush=True)
