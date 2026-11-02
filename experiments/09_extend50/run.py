"""Chronological test-then-train replay; four independent comparison arms."""
import argparse,hashlib,json,os,socket,sys,time
from pathlib import Path
import numpy as np
import torch
from pyscf import gto,dft,lib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from online_hres.ao_layout import AOLayout
from online_hres.temporal_model import TemporalResidualModel
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--arm',type=int,required=True); p.add_argument('--baseline',required=True); a=p.parse_args()
method=['online','frozen','previous_density','previous_hamiltonian'][a.arm]
out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
lib.num_threads(4); torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.manual_seed(2026)
base=Path(a.baseline); ckpt=Path('/scratch/wz2999/experiments/hres_rotation_training/18665352/best.pt'); sha=hashlib.sha256(ckpt.read_bytes()).hexdigest()
initial=np.load(base/'frame_000.npz'); z=initial['atomic_numbers']
def molecule(r):return gto.M(atom=list(zip(z.tolist(),r)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=0)
model=None; opt=None
if method in ['online','frozen']:
 model=TemporalResidualModel(AOLayout.from_pyscf(molecule(initial['coordinates_angstrom'])),hidden_size=8,bottle_hidden_size=4,num_gnn_layers=1,num_ham_gnn_layers=1,zero_init=False).double().eval()
 model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model_state_dict'])
 if method=='online':opt=torch.optim.Adam(model.parameters(),lr=1e-3)
config=dict(method=method,hostname=socket.gethostname(),baseline=str(base),initial_checkpoint=str(ckpt),checkpoint_sha256=sha,frames=50,updates_per_frame=5 if method=='online' else 0,learning_rate=1e-3 if method=='online' else None,loss='mean squared residual error normalized by current label RMS; training only',gradient_clip_norm=10.,replay_buffer=False,training_scope='current frame only; no future labels',torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),pyscf_threads=lib.num_threads(),conv_tol=1e-10,conv_tol_grad=1e-7,scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry')
previous_run=Path('/scratch/wz2999/experiments/hres_online_replay/18722883')/str(a.arm)
previous=json.loads((previous_run/'result.json').read_text())
records=previous['records']; assert len(records)==12 and records[-1]['step']==12
if method=='online':
 resume=previous_run/'checkpoint_012.pt'
 state=torch.load(resume,map_location='cpu',weights_only=True)
 assert state['trained_through_frame']==12
 model.load_state_dict(state['model_state_dict']); opt.load_state_dict(state['optimizer_state_dict'])
 config['resumed_checkpoint']=str(resume)
 config['resume_checkpoint_sha256']=hashlib.sha256(resume.read_bytes()).hexdigest()
 # Original checkpoints omit RNG state. Restore weights/Adam exactly, use a recorded new RNG seed.
 torch.manual_seed(2038)
 config['resume_rng_seed']=2038
config['prior_results']=str(previous_run/'result.json')
config['prior_hostname']=previous['config']['hostname']
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
(out/'progress.json').write_text(json.dumps(records,indent=2)+'\n')
print('ARM_RESUMED',method,12,flush=True)
for step in range(13,51):
 prev=np.load(base/f'frame_{step-1:03d}.npz'); current=np.load(base/f'frame_{step:03d}.npz')
 # Before prediction, access only the current geometry; all electronic inputs are past-frame data.
 rp=prev['coordinates_angstrom']; r=current['coordinates_angstrom']; hp=prev['hamiltonian_hartree']; dp=prev['density']; mol=molecule(r); s=mol.intor('int1e_ovlp')
 inputs=[torch.tensor(x,dtype=torch.float64) for x in [rp,r,hp]]
 prediction_time=prediction_cpu=0.; delta=None
 if model is not None:
  if step==13:
   with torch.no_grad(): model(*inputs)
  wall=time.perf_counter(); cpu=time.process_time()
  with torch.no_grad(): delta=model(*inputs).detach().numpy()
  prediction_time=time.perf_counter()-wall; prediction_cpu=time.process_time()-cpu
  assert np.isfinite(delta).all()
  np.savez_compressed(out/f'prediction_{step:03d}.npz',residual=delta,trained_through_frame=step-1 if method=='online' else 0)
 m=mol.copy(); m.verbose=4; m.output=str(out/f'scf_{step:03d}.log'); m.build(False,False)
 mf=dft.RKS(m); mf.xc='b3lyp'; mf.grids.level=3; mf.max_memory=6000; mf.max_cycle=100; mf.conv_tol=1e-10; mf.conv_tol_grad=1e-7; mf.chkfile=str(out/f'scf_{step:03d}.chk')
 start=time.perf_counter()
 if method=='previous_density':dm=dp.copy(); hg=None
 else:
  hg=hp+(delta if delta is not None else 0.); e,c=mf.eig(hg,s); dm=mf.make_rdm1(c,mf.get_occ(e,c))
 init_time=time.perf_counter()-start; hist=[]; mf.callback=lambda env:hist.append(float(env['e_tot']))
 wall=time.perf_counter(); energy=mf.kernel(dm0=dm); scf_time=time.perf_counter()-wall
 row=dict(step=step,method=method,converged=bool(mf.converged),cycles=len(hist),prediction_seconds=prediction_time,prediction_cpu_seconds=prediction_cpu,initialization_seconds=init_time,scf_seconds=scf_time,training_seconds=0.,force_seconds=0.)
 if not mf.converged:
  row['consistent']=False; records.append(row);(out/'progress.json').write_text(json.dumps(records,indent=2)+'\n');raise RuntimeError('SCF failed; do not train on invalid labels')
 d=mf.make_rdm1(); h=mf.get_fock(dm=d); comm=float(np.max(np.abs(h@d@s-s@d@h)))
 wall=time.perf_counter(); forces=-mf.nuc_grad_method().kernel();row['force_seconds']=time.perf_counter()-wall
 # Reference labels become available only AFTER the prediction and SCF run.
 hr=current['hamiltonian_hartree']; dr=current['density']; er=float(current['energy_hartree']); fr=current['forces_hartree_per_bohr']
 se,sv=np.linalg.eigh(s); sh=(sv*np.sqrt(se))@sv.T
 row.update(initial_h_rmse_hartree=float(np.sqrt(np.mean((hg-hr)**2))) if hg is not None else None,initial_density_error=float(np.linalg.norm(sh@(dm-dr)@sh,'fro')/mol.nelectron),energy_error_hartree=abs(float(energy)-er),max_force_error_hartree_per_bohr=float(np.max(np.abs(forces-fr))),final_density_error=float(np.linalg.norm(sh@(d-dr)@sh,'fro')/mol.nelectron),commutator_max=comm)
 row['consistent']=bool(row['energy_error_hartree']<1e-8 and row['max_force_error_hartree_per_bohr']<1e-6 and row['final_density_error']<1e-7 and comm<1e-6)
 if not row['consistent']:
  records.append(row);(out/'progress.json').write_text(json.dumps(records,indent=2)+'\n');raise RuntimeError('Electronic solution differs; stop before training')
 if method=='online':
  # Train on this arm's just-converged SCF, NOT the tighter future/reference trajectory labels.
  wall=time.perf_counter(); target=torch.tensor(h-hp,dtype=torch.float64); scale=max(float(target.square().mean().sqrt()),1e-8);losses=[]
  for update in range(5):
   opt.zero_grad(set_to_none=True); pred=model(*inputs); loss=((pred-target)/scale).square().mean(); losses.append(float(loss.detach()));assert np.isfinite(losses[-1]); loss.backward()
   assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
   torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
  row['training_seconds']=time.perf_counter()-wall;row['training_losses']=losses
  torch.save(dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),trained_through_frame=step,config=config,torch_rng_state=torch.get_rng_state()),out/f'checkpoint_{step:03d}.pt')
 row['guess_plus_scf_seconds']=prediction_time+init_time+scf_time
 row['accounted_step_seconds']=row['guess_plus_scf_seconds']+row['force_seconds']+row['training_seconds']
 records.append(row);(out/'progress.json').write_text(json.dumps(records,indent=2)+'\n')
 print('STEP',step,method,'cycles',len(hist),'H_RMSE',row['initial_h_rmse_hartree'],'train_s',row['training_seconds'],flush=True)
assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==sha
summary=dict(method=method,frames=len(records),cycles_total=sum(r['cycles'] for r in records),cycles_mean=float(np.mean([r['cycles'] for r in records])),consistent=sum(r['consistent'] for r in records),initial_h_rmse_mean_hartree=float(np.mean([r['initial_h_rmse_hartree'] for r in records])) if method!='previous_density' else None)
for key in ['prediction_seconds','prediction_cpu_seconds','initialization_seconds','scf_seconds','force_seconds','training_seconds','guess_plus_scf_seconds','accounted_step_seconds']:
 summary[key+'_mean']=float(np.mean([r[key] for r in records]));summary[key+'_total']=sum(r[key] for r in records)
(out/'result.json').write_text(json.dumps(dict(config=config,summary=summary,records=records),indent=2)+'\n');print('ARM_FINISHED',json.dumps(summary),flush=True)
