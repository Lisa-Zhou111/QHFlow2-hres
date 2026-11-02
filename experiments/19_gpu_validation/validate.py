import json,time,os,socket
from pathlib import Path
from math import comb
import numpy as np
import cupy as cp
import pyscf,gpu4pyscf
from pyscf import gto,dft,lib
from importlib.metadata import version
out=Path('/scratch/wz2999/experiments/extrapolation_gpu_validation')
base=Path('/scratch/wz2999/experiments/hres_md10ps_h200/baseline')
lib.num_threads(3)
name=cp.cuda.runtime.getDeviceProperties(0)['name'];name=name.decode() if isinstance(name,bytes) else name
assert 'H200' in name,name
report={'device':name,'hostname':socket.gethostname(),'versions':{n:version(n) for n in ['pyscf','gpu4pyscf-cuda12x','numpy','scipy']},'pairs':[],'criteria':{'energy_abs_Ha':1e-8,'force_max_Ha_bohr':1e-6,'cycles_equal':True,'speedup_required':1.1},'scope':'same-node sequential CPU/GPU direct SCF; 3 CPU threads; original reference-history guesses'}
def save():
 t=out/'validation.tmp';t.write_text(json.dumps(report,indent=2));t.replace(out/'validation.json')
def sync(): cp.cuda.Stream.null.synchronize()
def arr(x):return cp.asnumpy(x) if isinstance(x,cp.ndarray) else np.asarray(x)
def make(mol):
 m=dft.RKS(mol);m.xc='b3lyp';m.grids.level=3;m.max_memory=6000;m.max_cycle=100;m.conv_tol=1e-9;m.conv_tol_grad=None;m.chkfile=None
 return m
cases=[(100,k) for k in range(1,5)]+[(300,1),(300,4)]
for idx,(frame,order) in enumerate(cases):
 cur=np.load(base/f'frame_{frame:03d}.npz');z=cur['atomic_numbers'];mol=gto.M(atom=list(zip(z.tolist(),cur['coordinates_angstrom'])),basis='6-31g*',unit='Angstrom',cart=False,charge=0,spin=0,verbose=0)
 t=time.perf_counter();n=order+1;hg=sum((-1)**(j+1)*comb(n,j)*np.load(base/f'frame_{frame-j:03d}.npz')['hamiltonian_hartree'] for j in range(1,n+1));m=make(mol);s=mol.intor('int1e_ovlp');e,c=m.eig(hg,s);dm=m.make_rdm1(c,m.get_occ(e,c));guess_seconds=time.perf_counter()-t
 results={};forces={}
 for backend in (['cpu','gpu'] if idx%2==0 else ['gpu','cpu']):
  mf=make(mol)
  if backend=='gpu':
   cpu_settings={k:getattr(mf,k) for k in ['conv_tol','conv_tol_grad','max_cycle','diis_space','diis_start_cycle','diis_damp','damp','level_shift','direct_scf','direct_scf_tol','conv_check']}
   mf=mf.to_gpu()
   for k,v in cpu_settings.items():setattr(mf,k,v)
   mf.grids.level=3
   assert not getattr(mf,'with_df',None),'Density fitting forbidden'
  print('SETTINGS',backend,{k:getattr(mf,k) for k in ['conv_tol','conv_tol_grad','diis_space','diis_start_cycle','damp','level_shift']},'grid',mf.grids.level,flush=True)
  assert mf.conv_tol==1e-9 and mf.conv_tol_grad is None
  assert mf.grids.level==3 and mf.diis_space==8 and mf.diis_start_cycle==1 and mf.damp==0 and mf.level_shift==0
  hist=[]
  def cb(env):hist.append({'iteration':int(env['cycle'])+1,'norm_gorb':float(env['norm_gorb']),'energy':float(env['e_tot'])})
  mf.callback=cb;sync();t=time.perf_counter()
  energy=mf.kernel(dm0=cp.asarray(dm) if backend=='gpu' else dm.copy());sync();scf=time.perf_counter()-t
  assert mf.converged
  t=time.perf_counter();f=-arr(mf.nuc_grad_method().kernel());sync();force=time.perf_counter()-t
  forces[backend]=f
  results[backend]={'energy':float(energy),'cycles':len(hist),'scf_seconds':scf,'force_seconds':force,'scf_force_seconds':scf+force,'accounted_seconds':guess_seconds+scf+force,'callback':hist,'class':str(type(mf)),'grid_size':len(mf.grids.weights),'direct_scf_tol':mf.direct_scf_tol}
  np.savez(out/f'frame{frame}_order{order}_{backend}.npz',forces=f,initial_density=dm)
 pair={'frame':frame,'order':order,'first_pair_cold':idx==0,'results':results,'energy_abs_difference':abs(results['cpu']['energy']-results['gpu']['energy']),'force_max_difference':float(np.max(np.abs(forces['cpu']-forces['gpu']))),'cycles_difference':results['gpu']['cycles']-results['cpu']['cycles'],'speedup':results['cpu']['accounted_seconds']/results['gpu']['accounted_seconds']}
 pair['consistent']=pair['energy_abs_difference']<1e-8 and pair['force_max_difference']<1e-6 and pair['cycles_difference']==0 and results['cpu']['grid_size']==results['gpu']['grid_size']
 report['pairs'].append(pair);save();print('PAIR',frame,order,pair['consistent'],pair['speedup'],flush=True)
report['all_consistent']=all(p['consistent'] for p in report['pairs'])
warm=report['pairs'][1:];report['warm_speedup']=sum(p['results']['cpu']['accounted_seconds'] for p in warm)/sum(p['results']['gpu']['accounted_seconds'] for p in warm)
report['migration_gate_passed']=report['all_consistent'] and report['warm_speedup']>1.1 and all(p['speedup']>1 for p in warm)
report['complete']=True;save();print('VALIDATION_COMPLETE',report['migration_gate_passed'],flush=True)
