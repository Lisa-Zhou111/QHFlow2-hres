"""Independent D/E NVE: own forces drive ASE VelocityVerlet, no future trajectory reads."""
import argparse,ast,json,os,sys,time,shutil,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ase import Atoms,units
from ase.calculators.calculator import Calculator,all_changes
from ase.md.verlet import VelocityVerlet
import wandb
p=argparse.ArgumentParser();p.add_argument('--arm',choices=['D','E'],required=True);p.add_argument('--end',type=int,default=300);args=p.parse_args()
assert 1<=args.end<=300
repo=Path('/home/wz2999/projects/QHFlow2-hres')
here=Path(__file__).parent
out=Path('/scratch/wz2999/experiments/independent_md_300')/args.arm
out.mkdir(parents=True,exist_ok=True)
source0=Path('/scratch/wz2999/experiments/hres_md10ps_h200/baseline/frame_000.npz')
if not (out/'frame_000.npz').exists():shutil.copy2(source0,out/'frame_000.npz')
sys.path.insert(0,str(here))
source=(here/'source_run.py').read_text()
prefix=source[:source.index('run=None')]
prefix='\n'.join(l for l in prefix.splitlines() if not l.startswith('p=argparse.ArgumentParser'))
body=source[source.index('for step in range(last+1,a.end+1):'):]
tree=ast.parse(body);loop=tree.body[0]
nodes=loop.body
cut=next(i for i,n in enumerate(nodes) if isinstance(n,ast.If) and "latest.tmp" in ast.unparse(n))
body=ast.unparse(ast.Module(body=nodes[:cut],type_ignores=[]))
body=body.replace("wait_file(base / f'frame_{step:03d}.npz')","")
body=body.replace("current = np.load(base / f'frame_{step:03d}.npz')","current = {'coordinates_angstrom': next_positions, 'atomic_numbers': z}")
body=body.replace("hr = current['hamiltonian_hartree']","hr = h.copy()").replace("dr = current['density']","dr = d.copy()").replace("er = float(current['energy_hartree'])","er = float(energy)").replace("fr = current['forces_hartree_per_bohr']","fr = forces.copy()")
# Error targets are the current arm's converged solution, not external trajectory labels.
body=body.replace("row['consistent'] = bool", "row['scf_solution_valid'] = bool").replace("if not row['consistent']:", "if not row['scf_solution_valid']:")
assert "current['hamiltonian" not in body and "frame_{step:03d}" not in body
prefix=prefix.replace("mf.conv_tol=1e-10","mf.conv_tol=1e-11")
body=body.replace("mf.conv_tol = 1e-10","mf.conv_tol = 1e-11").replace("mf.conv_tol_grad = 1e-07","mf.conv_tol_grad = 1e-08")
a=SimpleNamespace(arm=args.arm,phase='full',output=str(out),baseline=str(out),end=args.end)
g={'__file__':str(here/'source_run.py'),'a':a}
exec(compile(prefix,str(here/'source_run.py'),'exec'),g)
one=compile(body,'independent_scf_body','exec')
g['config'].update(scope='Independent NVE MD; own converged forces advance positions and velocities',integrator='ASE VelocityVerlet',ensemble='NVE',dt_fs=1.,frames=300,conv_tol=1e-11,conv_tol_grad=1e-8,initialization_note='Original synthetic NN checkpoint; common original positions and velocities; own initial SCF recomputed',error_reference='Own converged SCF at own current geometry; no independent electronic-solution equivalence claim')
atomic_json=g['atomic_json'];atomic_json(out/'config.json',g['config'])
def saveframe(path,**values):
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**values)
 tmp.replace(path)
last=g['last'];z=g['z'];snap=np.load(out/f'frame_{last:03d}.npz')
atoms=Atoms(numbers=z,positions=snap['coordinates_angstrom']);atoms.set_velocities(snap['velocities_ase'])
class OwnCalculator(Calculator):
 implemented_properties=['energy','forces']
 def calculate(self,atoms=None,properties=('energy','forces'),system_changes=all_changes):
  super().calculate(atoms,properties,system_changes)
  g['next_positions']=self.atoms.positions.copy()
  exec(one,g)
  self.results={'energy':float(g['energy'])*units.Hartree,'forces':g['forces']*units.Hartree/units.Bohr}
calc=OwnCalculator()
if last==0:
 mol=g['molecule'](atoms.positions);mf=g['dft'].RKS(mol);mf.xc='b3lyp';mf.grids.level=3;mf.conv_tol=1e-11;mf.conv_tol_grad=1e-8;mf.max_cycle=100;mf.max_memory=6000;mf.chkfile=None
 energy=mf.kernel(dm0=snap['density']);assert mf.converged
 density=mf.make_rdm1();forces=-mf.nuc_grad_method().kernel();assert np.isfinite(forces).all()
 state0=dict(atomic_numbers=z,coordinates_angstrom=atoms.positions,velocities_ase=atoms.get_velocities(),energy_hartree=float(energy),hamiltonian_hartree=mf.get_fock(dm=density),density=density,overlap=mf.get_ovlp(),forces_hartree_per_bohr=forces)
 total0=float(energy)+atoms.get_kinetic_energy()/units.Hartree
 saveframe(out/'frame_000.npz',**state0,total_hartree=total0)
 snap=np.load(out/'frame_000.npz')
calc.atoms=atoms.copy();calc.results={'energy':float(snap['energy_hartree'])*units.Hartree,'forces':snap['forces_hartree_per_bohr']*units.Hartree/units.Bohr}
atoms.calc=calc
initial=np.load(out/'frame_000.npz');total0=float(initial['total_hartree']);r0=initial['coordinates_angstrom'].copy()
run=None
try:
 run=wandb.init(entity='jl16678-new-york-university',project='ablation',id='hres-independent-md300-'+args.arm,name='independent-MD-'+args.arm+'-300',group='independent-MD-300',resume='allow',dir=str(out),config=g['config'])
 run.define_metric('frame');run.define_metric('*',step_metric='frame')
 for i in range(1,last+1):
  if i>=run.step:
   r=json.loads((out/f'result_{i:05d}.json').read_text());run.log({'frame':i,**{k:v for k,v in r.items() if isinstance(v,(float,int,bool))}},step=i)
except Exception as exc:atomic_json(out/'wandb_error.json',{'error':str(exc)})
dyn=VelocityVerlet(atoms,timestep=units.fs)
for step in range(last+1,args.end+1):
 wall=time.perf_counter();g['step']=step;dyn.run(1)
 row=g['row'];kin=atoms.get_kinetic_energy()/units.Hartree;pot=atoms.get_potential_energy()/units.Hartree
 distances=atoms.get_all_distances();distances+=np.eye(len(z))*1e6
 row.update(time_fs=float(step),potential_hartree=pot,kinetic_hartree=kin,total_hartree=pot+kin,energy_drift_hartree=pot+kin-total0,temperature_K=2*kin*units.Hartree/((3*len(z)-3)*units.kB),momentum_ase=atoms.get_momenta().sum(axis=0).tolist(),momentum_norm=float(np.linalg.norm(atoms.get_momenta().sum(axis=0))),rms_displacement_angstrom=float(np.sqrt(np.mean(np.sum((atoms.positions-r0)**2,axis=1)))),min_distance_angstrom=float(distances.min()),max_force_eV_per_A=float(np.max(np.abs(atoms.get_forces()))),md_step_wall_seconds=time.perf_counter()-wall)
 # Remove tautological external-consistency errors: there is no external reference trajectory here.
 for k in ['energy_error_hartree','max_force_error_hartree_per_bohr','final_density_error']:row.pop(k,None)
 assert np.isfinite(atoms.get_velocities()).all() and np.isfinite(row['total_hartree'])
 saveframe(out/f'frame_{step:03d}.npz',atomic_numbers=z,coordinates_angstrom=atoms.positions,velocities_ase=atoms.get_velocities(),energy_hartree=pot,hamiltonian_hartree=g['h'],density=g['d'],overlap=g['s'],forces_hartree_per_bohr=g['forces'],total_hartree=pot+kin)
 if args.arm=='D':
  tmp=out/'latest.tmp';torch.save(dict(model_state_dict=g['model'].state_dict(),optimizer_state_dict=g['opt'].state_dict(),trained_through_frame=step,torch_rng_state=torch.get_rng_state(),record=row,config=g['config']),tmp);tmp.replace(out/'latest.pt')
  if step==args.end:shutil.copy2(out/'latest.pt',out/f'checkpoint_{step:05d}.pt')
 atomic_json(out/f'result_{step:05d}.json',row);atomic_json(out/'progress.json',row)
 if run is not None:
  try:run.log({'frame':step,**{k:v for k,v in row.items() if isinstance(v,(int,float,bool))}},step=step)
  except Exception as exc:print('WANDB_LOG_ERROR',str(exc),flush=True)
 print('INDEPENDENT_MD_FRAME',args.arm,step,row['energy_drift_hartree'],row['cycles'],flush=True)
if run is not None:run.finish()
print('INDEPENDENT_MD_COMPLETE',args.arm,args.end,flush=True)

