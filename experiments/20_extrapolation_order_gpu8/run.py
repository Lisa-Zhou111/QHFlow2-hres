"""GPU polynomial-H extrapolation orders 1-8; no NN; teacher-forced replay."""
import argparse,json,os,socket,sys,time
from pathlib import Path
import numpy as np
import cupy as cp
import gpu4pyscf  # noqa: registers GPU backend with PySCF
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'11_md10ps_cpu'))
from hres_io import atomic_json,wait_file
import wb
from math import comb
from pyscf import gto,dft,lib

p=argparse.ArgumentParser()
p.add_argument('--output',required=True)
p.add_argument('--end',type=int,required=True)
p.add_argument('--order',type=int,choices=[1,2,3,4,5,6,7,8],required=True)
p.add_argument('--baseline',required=True)
a=p.parse_args()

out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
lib.num_threads(3)
base=Path(a.baseline)
initial=np.load(wait_file(base/'frame_000.npz')); z=initial['atomic_numbers']; h_shape=initial['hamiltonian_hartree'].shape

def molecule(r):
    return gto.M(atom=list(zip(z.tolist(),r)),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=0)

def sync():
    cp.cuda.Stream.null.synchronize()

gpu_name=cp.cuda.runtime.getDeviceProperties(0)['name']
if isinstance(gpu_name,bytes): gpu_name=gpu_name.decode()

config=dict(
    method='polynomial_H_extrapolation',hostname=socket.gethostname(),baseline=str(base),
    frames=a.end,dt_fs=1.0,device='gpu',gpu_name=gpu_name,
    pyscf_threads=lib.num_threads(),conv_tol=1e-9,conv_tol_grad=None,
    conv_tol_grad_effective=1e-9**0.5,
    scope='Teacher-forced chronological replay on existing DFT trajectory; no network-driven MD geometry',
    extrapolation_order=a.order,history_frames=a.order+1,comparison_start=5,
    baseline_kind='polynomial_H',objective='none',
    process_job_id=os.environ.get('SLURM_JOB_ID'),
)

files=list(out.glob('result_*.json'))
last=max([int(f.stem.split('_')[1]) for f in files],default=0)
assert last<=a.end<=10000
config['restart_after_frame']=last
atomic_json(out/'config.json',config)

run=None
try: run=wb.start(out,a.order,config)
except Exception as exc:
    atomic_json(out/'wandb_error.json',dict(error=str(exc)[:1000]))
    print('WANDB_UNAVAILABLE: local records remain authoritative',flush=True)

if run is not None:
    for past in range(1,last+1):
        if past>=run.step: wb.log(run,json.loads((out/f'result_{past:05d}.json').read_text()))

for step in range(last+1,a.end+1):
    wait_file(base/f'frame_{step:03d}.npz')
    frame_started=time.perf_counter()
    current=np.load(base/f'frame_{step:03d}.npz')
    r=current['coordinates_angstrom']; mol=molecule(r); s=mol.intor('int1e_ovlp')
    n_history=min(a.order+1,step)
    coefficients=[(-1)**(j+1)*comb(n_history,j) for j in range(1,n_history+1)]

    wall=time.perf_counter()
    hbase=np.zeros(h_shape)
    for j,coef in enumerate(coefficients,1):
        with np.load(base/f'frame_{step-j:03d}.npz') as history:
            assert np.array_equal(history['atomic_numbers'],z)
            assert history['hamiltonian_hartree'].shape==h_shape
            hbase+=coef*history['hamiltonian_hartree']
    extrapolation_seconds=time.perf_counter()-wall

    assert np.isfinite(hbase).all() and np.allclose(hbase,hbase.T,atol=1e-12,rtol=0)
    assert np.array_equal(current['atomic_numbers'],z) and hbase.shape==s.shape

    # Build initial DM on CPU; keep mf_cpu alive for eig() in diagnostics.
    mf_cpu=dft.RKS(mol); mf_cpu.xc='b3lyp'; mf_cpu.grids.level=3; mf_cpu.max_memory=6000
    mf_cpu.max_cycle=100; mf_cpu.conv_tol=1e-9; mf_cpu.conv_tol_grad=None; mf_cpu.chkfile=None; mf_cpu.verbose=0
    hg=hbase.copy()
    start=time.perf_counter()
    e,c=mf_cpu.eig(hg,s); dm=mf_cpu.make_rdm1(c,mf_cpu.get_occ(e,c))

    # Migrate to GPU, restore settings explicitly (to_gpu() may not preserve all).
    cpu_settings={k:getattr(mf_cpu,k) for k in ['conv_tol','conv_tol_grad','max_cycle','diis_space','diis_start_cycle','damp','level_shift','direct_scf','direct_scf_tol','conv_check']}
    mf=mf_cpu.to_gpu()
    for k,v in cpu_settings.items(): setattr(mf,k,v)
    mf.grids.level=3
    init_time=time.perf_counter()-start

    hist=[]; mf.callback=lambda env:hist.append(float(env['e_tot']))
    sync(); wall=time.perf_counter()
    energy=mf.kernel(dm0=cp.asarray(dm))
    sync(); scf_time=time.perf_counter()-wall

    row=dict(step=step,method='E',phase='full',
             linear_fallback=bool(n_history<a.order+1),
             extrapolation_order=a.order,effective_order=n_history-1,
             comparison_eligible=bool(step>=5),
             converged=bool(mf.converged),cycles=len(hist),
             prediction_seconds=extrapolation_seconds,prediction_cpu_seconds=0.,
             initialization_seconds=init_time,scf_seconds=scf_time,
             training_seconds=0.,force_seconds=0.)

    if not mf.converged:
        row['consistent']=False; atomic_json(out/'failure.json',row)
        raise RuntimeError('SCF failed at step %d'%step)

    # Post-SCF on GPU; convert to numpy for commutator.
    post_start=time.perf_counter()
    d_gpu=mf.make_rdm1(); h_gpu=mf.get_fock(dm=d_gpu)
    sync(); row['post_scf_fock_seconds']=time.perf_counter()-post_start
    d=cp.asnumpy(d_gpu); h=cp.asnumpy(h_gpu)
    comm=float(np.max(np.abs(h@d@s-s@d@h)))

    # Forces on GPU.
    wall=time.perf_counter()
    forces=-cp.asnumpy(mf.nuc_grad_method().kernel())
    sync(); row['force_seconds']=time.perf_counter()-wall

    hr=current['hamiltonian_hartree']; dr=current['density']
    er=float(current['energy_hartree']); fr=current['forces_hartree_per_bohr']
    se,sv=np.linalg.eigh(s); sh=(sv*np.sqrt(se))@sv.T
    row.update(
        initial_h_rmse_hartree=float(np.sqrt(np.mean((hg-hr)**2))),
        initial_density_error=float(np.linalg.norm(sh@(dm-dr)@sh,'fro')/mol.nelectron),
        energy_error_hartree=abs(float(energy)-er),
        max_force_error_hartree_per_bohr=float(np.max(np.abs(forces-fr))),
        final_density_error=float(np.linalg.norm(sh@(d-dr)@sh,'fro')/mol.nelectron),
        commutator_max=comm,
    )
    row['consistent']=bool(
        row['energy_error_hartree']<1e-8 and
        row['max_force_error_hartree_per_bohr']<1e-6 and
        row['final_density_error']<1e-7 and comm<1e-6)

    # Orbital diagnostics; use mf_cpu.eig (generalized eigensolver, numpy arrays).
    diagnostic_start=time.perf_counter()
    eref,cref=mf_cpu.eig(hr,s); ng=mol.nelectron//2
    eg,cg=mf_cpu.eig(hg,s)
    overlap=cref[:,:ng].T@s@cg[:,:ng]; sing=np.linalg.svd(overlap,compute_uv=False)
    row['virtual_electron_leakage']=float(2*np.sum(1-np.clip(sing**2,0,1)))
    row['occupied_subspace_mismatch_count']=int(np.sum(sing**2<.5))
    row['predicted_gap_hartree']=float(eg[ng]-eg[ng-1])
    row['reference_gap_hartree']=float(eref[ng]-eref[ng-1])
    mo=cref.T@hg@cref; oo=np.linalg.eigvalsh(mo[:ng,:ng]); vv=np.linalg.eigvalsh(mo[ng:,ng:])
    order_idx=np.argsort(np.r_[oo,vv])[:ng]
    row['block_diagonal_wrong_occupied_count']=int(np.sum(order_idx>=ng))
    row['diagnostic_seconds']=time.perf_counter()-diagnostic_start+row['post_scf_fock_seconds']

    row['guess_plus_scf_seconds']=extrapolation_seconds+init_time+scf_time
    row['accounted_step_seconds']=row['guess_plus_scf_seconds']+row['force_seconds']
    row['total_with_diagnostics_seconds']=row['accounted_step_seconds']+row['diagnostic_seconds']
    row['hostname']=socket.gethostname(); row['job_id']=os.environ.get('SLURM_JOB_ID')
    row['frame_compute_seconds']=time.perf_counter()-frame_started
    row['scf_energy_history']=hist

    atomic_json(out/f'result_{step:05d}.json',row)
    atomic_json(out/'progress.json',row)
    try: wb.log(run,row)
    except Exception as exc: print('WANDB_LOG_ERROR',type(exc).__name__,flush=True)
    print('STEP',step,'cycles',len(hist),'H_RMSE',row['initial_h_rmse_hartree'],flush=True)

print('SEGMENT_COMPLETE',a.end,flush=True)
if run is not None: run.finish()
